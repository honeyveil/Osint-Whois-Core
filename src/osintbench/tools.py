import asyncio
import base64
import contextlib
import gzip
import hashlib
import io
import json
import math
import os
import random
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import anyio
import httpx
import trafilatura
import verifiers.v1 as vf
from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError
from PIL import ExifTags, TiffImagePlugin
from PIL import Image as PILImage
from pydantic import Field
from charoite import Panorama, StreetViewError
from shungite import Coordinates

USER_AGENT = "osintbench/0.2 (+https://github.com/honeyveil/Osint-Whois-Core)"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"
PANORAMA_RADIUS_M = 50.0
PANORAMA_SIZE = (2048, 1024)
PAGE_CHARS = 8000
OVERPASS_ELEMENTS = 100
OVERPASS_KEPT = ("type", "id", "lat", "lon", "center", "bounds", "tags")
LENS_RESULTS = 10
REQUEST_KEYED = ("params", "json", "data", "content")
RESPONSE_HEADERS = ("content-type",)
EXIF_POINTERS = {
    ExifTags.IFD.Exif,
    ExifTags.IFD.GPSInfo,
    ExifTags.IFD.Interop,
    ExifTags.IFD.MakerNote,
}

ImageName = Annotated[
    str,
    Field(description="A case image filename exactly as the case lists it, e.g. '11_1.png'."),
]


CacheMode = Literal["live", "record", "replay"]


class OsintToolsConfig(vf.SharedToolsetConfig):
    images_dir: str
    cache_dir: str
    cache: CacheMode


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass(frozen=True)
class ToolCache:
    root: Path
    mode: CacheMode

    def entry(self, effect: str, inputs: dict[str, Any]) -> Path:
        digest = hashlib.sha256(canonical({"effect": effect, "inputs": inputs}).encode()).hexdigest()
        return self.root / effect / f"{digest}.json.gz"

    async def run(self, effect: str, inputs: dict[str, Any], perform: Callable[[], Awaitable[Any]]) -> Any:
        if self.mode == "live":
            return await perform()
        path = self.entry(effect, inputs)
        stored = self.load(path)
        if stored is None and self.mode == "replay":
            raise ToolError(f"Replay miss: no recorded {effect} call for {canonical(inputs)}")
        if stored is None or (self.mode == "record" and "error" in stored):
            try:
                outcome = {"value": await perform()}
            except ToolError as e:
                outcome = {"error": str(e)}
            (self.claim if stored is None else self.overwrite)(path, {"key": {"effect": effect, "inputs": inputs}} | outcome)
            stored = self.load(path)
        if "error" in stored:
            raise ToolError(stored["error"])
        return stored["value"]

    def load(self, path: Path) -> dict[str, Any] | None:
        return json.loads(gzip.decompress(path.read_bytes())) if path.is_file() else None

    def claim(self, path: Path, entry: dict[str, Any]) -> None:
        with self.staged(path, entry) as temp, contextlib.suppress(FileExistsError):
            path.hardlink_to(temp)

    def overwrite(self, path: Path, entry: dict[str, Any]) -> None:
        with self.staged(path, entry) as temp:
            os.replace(temp, path)

    @contextlib.contextmanager
    def staged(self, path: Path, entry: dict[str, Any]) -> Iterator[Path]:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temp.write_bytes(gzip.compress(canonical(entry).encode(), mtime=0))
            yield temp
        finally:
            temp.unlink(missing_ok=True)


@dataclass(frozen=True)
class CaseImages:
    root: Path

    def resolve(self, name: str) -> Path:
        path = self.root / name
        if Path(name).name != name or not path.is_file():
            raise ToolError(
                f"No case image named {name!r}. Pass a filename exactly as the case lists it, e.g. '11_1.png'."
            )
        return path


class Throttle:
    def __init__(self, interval: float) -> None:
        self.interval = interval
        self._lock = asyncio.Lock()
        self._ready = 0.0

    async def __aenter__(self) -> None:
        await self._lock.acquire()
        await asyncio.sleep(max(0.0, self._ready - time.monotonic()))

    async def __aexit__(self, *_: object) -> None:
        self._ready = time.monotonic() + self.interval
        self._lock.release()


@dataclass(frozen=True)
class LensMatch:
    title: str
    url: str
    thumbnail: str

    def image(self) -> Image:
        header, _, data = self.thumbnail.partition(",")
        if not (header.startswith("data:image/") and header.endswith(";base64")):
            raise ToolError("This result has no viewable thumbnail.")
        return Image(
            data=base64.b64decode(data),
            format=header.removeprefix("data:image/").removesuffix(";base64"),
        )


def thumbnail_jpeg(image: PILImage.Image) -> bytes:
    image.thumbnail(PANORAMA_SIZE)
    jpeg = io.BytesIO()
    image.save(jpeg, format="JPEG", quality=80)
    return jpeg.getvalue()


def http_client(transport: httpx.AsyncBaseTransport | None = None) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=transport,
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        timeout=30,
    )


def body_excerpt(response: httpx.Response) -> str:
    return " ".join(re.sub(r"<[^>]+>", " ", response.text).split())[:500]


def status_error(response: httpx.Response) -> ToolError:
    return ToolError(f"{response.url} answered HTTP {response.status_code}: {body_excerpt(response)}".rstrip(": "))


def clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else f"{text[:limit]} ... [truncated, {len(text)} chars total]"


def ddgs_text(query: str) -> list[dict[str, str]]:
    from ddgs import DDGS
    from ddgs.exceptions import DDGSException

    try:
        return DDGS().text(query, max_results=10)
    except DDGSException as e:
        raise ToolError(f"Web search for {query!r} failed: {e}") from e


def read_page(html: str) -> tuple[str | None, str | None]:
    metadata = trafilatura.extract_metadata(html)
    return (metadata.title if metadata else None), trafilatura.extract(html, include_comments=False)


def exif_value(value: Any) -> Any:
    match value:
        case bytes():
            text = value.rstrip(b"\x00").decode("ascii", "replace")
            return text if len(text) <= 256 and text.isprintable() else f"<{len(value)} bytes>"
        case TiffImagePlugin.IFDRational():
            number = float(value)
            return None if math.isnan(number) else number
        case tuple() | list():
            return [exif_value(v) for v in value]
        case str():
            return value.strip("\x00 ")
        case _:
            return value


def gps_degrees(dms: list[float], ref: str) -> float:
    degrees, minutes, seconds = dms
    value = degrees + minutes / 60 + seconds / 3600
    return -value if ref in ("S", "W") else value


def read_exif(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    with PILImage.open(path) as img:
        exif = img.getexif()
        tags = {**exif, **exif.get_ifd(ExifTags.IFD.Exif)}
        gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
    return (
        {ExifTags.TAGS.get(k, f"0x{k:04x}"): exif_value(v) for k, v in tags.items() if k not in EXIF_POINTERS},
        {ExifTags.GPSTAGS.get(k, f"0x{k:04x}"): exif_value(v) for k, v in gps.items()},
    )


def lens_search(path: Path) -> list[dict[str, str]]:
    from selenium import webdriver
    from selenium.common.exceptions import WebDriverException
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.support.ui import WebDriverWait

    options = Options()
    for argument in (
        "--headless=new",
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--disable-gpu",
        "--window-size=1920,1080",
        "--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "--disable-blink-features=AutomationControlled",
    ):
        options.add_argument(argument)
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_experimental_option("useAutomationExtension", False)

    try:
        driver = webdriver.Chrome(options=options)
    except WebDriverException as e:
        raise RuntimeError(f"Reverse image search is unavailable: {e.msg or type(e).__name__}") from e
    try:
        driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
        wait = WebDriverWait(driver, 15)
        driver.get("https://images.google.com")
        time.sleep(random.uniform(1, 3))
        wait.until(EC.element_to_be_clickable((By.CSS_SELECTOR, "[aria-label='Search by image']"))).click()
        time.sleep(random.uniform(0.5, 1.5))
        wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "input[type='file']"))).send_keys(
            str(path.resolve())
        )
        time.sleep(random.uniform(4, 6))
        matches: list[dict[str, str]] = []
        for match in driver.find_elements(By.CSS_SELECTOR, "div.srKDX.cvP2Ce > div"):
            try:
                matches.append(
                    {
                        "title": match.find_element(By.CSS_SELECTOR, "div.T3Fozb[aria-label]").get_attribute("aria-label"),
                        "url": match.find_elements(By.CSS_SELECTOR, "a[href]")[0].get_attribute("href"),
                        "thumbnail": match.find_element(By.CSS_SELECTOR, "img[src]").get_attribute("src"),
                    }
                )
            except (WebDriverException, IndexError):
                continue
            if len(matches) >= LENS_RESULTS:
                break
        return matches
    except WebDriverException as e:
        raise ToolError(f"Google reverse image search failed: {e.msg or type(e).__name__}") from e
    finally:
        driver.quit()


class OsintToolset(vf.Toolset[OsintToolsConfig]):
    TOOL_PREFIX = None

    def __init__(self, config: OsintToolsConfig) -> None:
        super().__init__(config)
        self.images = CaseImages(Path(config.images_dir))
        self.cache = ToolCache(Path(config.cache_dir), config.cache)
        self.throttles = {httpx.URL(NOMINATIM_URL).host: Throttle(1.0)}
        self.http = http_client()

    async def setup(self) -> None:
        self._exit_stack.push_async_callback(self.http.aclose)

    async def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        async def fetch() -> dict[str, Any]:
            async with self.throttles.get(httpx.URL(url).host, contextlib.nullcontext()):
                try:
                    response = await self.http.request(method, url, **kwargs)
                except httpx.HTTPError as e:
                    raise ToolError(f"Request to {url} failed: {type(e).__name__} {e}".rstrip()) from e
            if response.status_code == 429 or response.is_server_error:
                raise status_error(response)
            return {
                "status": response.status_code,
                "url": str(response.url),
                "headers": {k: response.headers[k] for k in RESPONSE_HEADERS if k in response.headers},
                "body": base64.b64encode(response.content).decode(),
            }

        inputs = {"method": method, "url": url} | {k: kwargs[k] for k in REQUEST_KEYED if k in kwargs}
        recorded = await self.cache.run("http", inputs, fetch)
        response = httpx.Response(
            recorded["status"],
            headers=recorded["headers"],
            content=base64.b64decode(recorded["body"]),
            request=httpx.Request(method, recorded["url"]),
        )
        if response.is_error:
            raise status_error(response)
        return response

    async def _lens(self, image: str) -> list[LensMatch]:
        path = self.images.resolve(image)
        found = await self.cache.run("lens", {"image": image}, lambda: anyio.to_thread.run_sync(lens_search, path))
        if not found:
            raise ToolError(f"Google reverse image search returned no matches for {image}.")
        return [LensMatch(**match) for match in found]

    @vf.tool
    async def web_search(
        self, query: Annotated[str, Field(description="The search query.")]
    ) -> list[dict[str, str]]:
        """Search the web (DuckDuckGo) and return the top 10 results, each with a title, URL and snippet. Use visit_website to read a result in full."""
        rows = await self.cache.run("ddgs", {"query": query}, lambda: anyio.to_thread.run_sync(ddgs_text, query))
        if not rows:
            raise ToolError(f"No web results for {query!r}. Try a different query.")
        return [
            {"title": row.get("title", "")[:200], "url": row.get("href", ""), "snippet": row.get("body", "")[:300]}
            for row in rows
        ]

    @vf.tool
    async def visit_website(
        self,
        url: Annotated[str, Field(description="The page URL. A missing scheme defaults to https://.")],
    ) -> dict[str, Any]:
        """Fetch a web page and return its title and main text (up to 8000 characters). Read-only: you cannot click, log in, or run scripts. Only HTML pages can be read."""
        response = await self._request("GET", url if "://" in url else f"https://{url}", timeout=15)
        kind = response.headers.get("content-type", "")
        if "html" not in kind:
            raise ToolError(f"{response.url} is {kind or 'of unknown type'}, not an HTML page.")
        title, content = await anyio.to_thread.run_sync(read_page, response.text)
        if not content:
            raise ToolError(f"No readable text found on {response.url}.")
        return {
            "url": str(response.url),
            "title": title,
            "status_code": response.status_code,
            "content": clip(content, PAGE_CHARS),
        }

    @vf.tool
    async def geocode(
        self,
        query: Annotated[
            str,
            Field(description="A place name or address, e.g. 'Niagara Falls' or '123 Main St, Toronto'."),
        ],
    ) -> list[dict[str, Any]]:
        """Look up a place name or address in OpenStreetMap (Nominatim) and return up to 5 matches, each with its full name, coordinates, OSM category and type, structured address, and bounding box."""
        response = await self._request(
            "GET",
            NOMINATIM_URL,
            params={"q": query, "format": "jsonv2", "limit": 5, "addressdetails": 1},
            timeout=15,
        )
        places = response.json()
        if not places:
            raise ToolError(f"No place matches {query!r}. Try a broader or differently spelled query.")
        return [
            {
                "display_name": place["display_name"],
                "lat": float(place["lat"]),
                "lng": float(place["lon"]),
                "category": place.get("category"),
                "type": place.get("type"),
                "address": place.get("address", {}),
                "boundingbox": dict(zip(("south", "north", "west", "east"), map(float, place["boundingbox"]))),
            }
            for place in places
        ]

    @vf.tool
    async def overpass_query(
        self,
        query: Annotated[
            str,
            Field(
                description=(
                    "An Overpass QL query. '[out:json][timeout:60];' is prepended when the query has no settings line. "
                    "Example: 'node[\"amenity\"=\"cafe\"](around:500,48.8584,2.2945); out;'"
                )
            ),
        ],
    ) -> dict[str, Any]:
        """Run an Overpass QL query against OpenStreetMap and return the element count plus the first 100 elements (type, id, tags, and coordinates: lat/lon for nodes; use 'out center;' to get a center point for ways and relations). Geometry and node lists are omitted."""
        body = query if query.lstrip().startswith("[") else f"[out:json][timeout:60];\n{query}"
        response = await self._request("POST", OVERPASS_URL, data={"data": body}, timeout=90)
        try:
            data = response.json()
        except ValueError as e:
            raise ToolError("Overpass did not return JSON. Use [out:json] in the settings line.") from e
        elements = data.get("elements", [])
        result: dict[str, Any] = {
            "count": len(elements),
            "truncated": len(elements) > OVERPASS_ELEMENTS,
            "elements": [{k: e[k] for k in OVERPASS_KEPT if k in e} for e in elements[:OVERPASS_ELEMENTS]],
        }
        if remark := data.get("remark"):
            result["remark"] = remark
        return result

    @vf.tool
    async def get_exif(self, image: ImageName) -> dict[str, Any] | str:
        """Read a case image's EXIF metadata: camera, timestamps, software, and GPS tags. When GPS coordinates are present they are also given as decimal lat/lng."""
        tags, gps = read_exif(self.images.resolve(image))
        if not tags and not gps:
            return f"{image} has no EXIF metadata."
        result: dict[str, Any] = {"image": image, "tags": tags}
        if gps:
            result["gps"] = gps
        if {"GPSLatitude", "GPSLatitudeRef", "GPSLongitude", "GPSLongitudeRef"} <= gps.keys():
            result["location"] = {
                "lat": gps_degrees(gps["GPSLatitude"], gps["GPSLatitudeRef"]),
                "lng": gps_degrees(gps["GPSLongitude"], gps["GPSLongitudeRef"]),
            }
        return result

    @vf.tool
    async def reverse_image_search(self, image: ImageName) -> list[dict[str, Any]]:
        """Reverse image search a case image on Google and return up to 10 visually matching pages, each with an index, page title and URL. Use view_reverse_image_result with the index to see a match's image."""
        return [
            {"index": index, "title": match.title, "url": match.url}
            for index, match in enumerate(await self._lens(image))
        ]

    @vf.tool
    async def view_reverse_image_result(
        self,
        image: ImageName,
        index: Annotated[int, Field(description="The result index from reverse_image_search for the same image.")],
    ) -> list[str | Image]:
        """Show the matching image of one reverse_image_search result for a case image, with its page title and URL."""
        matches = await self._lens(image)
        if not 0 <= index < len(matches):
            raise ToolError(f"No result {index} for {image}; valid indexes are 0-{len(matches) - 1}.")
        match = matches[index]
        return [f"Result {index} for {image}: {match.title}\n{match.url}", match.image()]

    @vf.tool
    async def street_view(
        self,
        lat: Annotated[float, Field(description="Latitude in decimal degrees, e.g. 40.7128.")],
        lng: Annotated[float, Field(description="Longitude in decimal degrees, e.g. -74.0060.")],
    ) -> list[str | Image]:
        """Show the Google Street View panorama nearest to a point (searched within 50 m), as a 360-degree equirectangular image, with its panorama id, exact coordinates, capture month when known, and distance from the requested point."""
        try:
            pano = await Panorama.near(self._request, lat, lng, PANORAMA_RADIUS_M)
            sphere = await pano.equirectangular(self._request, PANORAMA_SIZE[0])
        except StreetViewError as e:
            raise ToolError(str(e)) from e
        jpeg = await anyio.to_thread.run_sync(thumbnail_jpeg, sphere.image)
        distance = Coordinates(lat=lat, lng=lng).km_to(Coordinates(lat=pano.lat, lng=pano.lng))
        return [
            f"Panorama {pano.ref.id} at {pano.lat:.6f}, {pano.lng:.6f}, captured {pano.date or 'on an unknown date'}, "
            f"{distance:.3f} km from the requested point.",
            Image(data=jpeg, format="jpeg"),
        ]


if __name__ == "__main__":
    OsintToolset.run()
