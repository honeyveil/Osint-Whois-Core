import asyncio
import base64
import gzip
import io
import json
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import httpx
import pytest
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import CallToolResult, ImageContent, TextContent
from PIL import ExifTags
from PIL import Image as PILImage

from osintbench import tools
from osintbench.tools import (
    USER_AGENT,
    CacheMode,
    CaseImages,
    LensMatch,
    OsintToolsConfig,
    OsintToolset,
    Throttle,
    ToolCache,
    http_client,
)

FIXTURES = Path(__file__).parent / "fixtures" / "tools"
TOOL_NAMES = {
    "web_search",
    "visit_website",
    "geocode",
    "overpass_query",
    "get_exif",
    "reverse_image_search",
    "view_reverse_image_result",
    "street_view",
}

Handler = Callable[[httpx.Request], httpx.Response]


def jpeg_bytes(size: tuple[int, int], color: str = "red") -> bytes:
    buffer = io.BytesIO()
    PILImage.new("RGB", size, color).save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture
def images_dir(tmp_path: Path) -> Path:
    root = tmp_path / "images"
    (root / "sub").mkdir(parents=True)
    PILImage.new("RGB", (8, 8), "blue").save(root / "11_1.png")
    PILImage.new("RGB", (8, 8)).save(root / "sub" / "nested.png")
    PILImage.new("RGB", (8, 8)).save(tmp_path / "outside.png")

    exif = PILImage.Exif()
    exif[0x010F] = "TestCam"
    exif.get_ifd(ExifTags.IFD.Exif)[0x9003] = "2021:05:04 10:00:00"
    gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
    gps[1], gps[2], gps[3], gps[4] = "S", (33.0, 51.0, 36.0), "E", (151.0, 12.0, 54.0)
    PILImage.new("RGB", (8, 8), "green").save(root / "gps.jpg", exif=exif)
    return root


def toolset(images_dir: Path, handler: Handler | None = None, cache: CacheMode = "live") -> OsintToolset:
    instance = OsintToolset(
        OsintToolsConfig(images_dir=str(images_dir), cache_dir=str(images_dir.parent / "tool-cache"), cache=cache)
    )
    if handler is not None:
        instance.http = http_client(httpx.MockTransport(handler))
    return instance


async def call(instance: OsintToolset, name: str, **arguments: Any) -> CallToolResult:
    server = MCPServer("test")
    instance.register(server)
    result = await server.call_tool(name, arguments)
    assert isinstance(result, CallToolResult)
    return result


def texts(result: CallToolResult) -> list[str]:
    return [block.text for block in result.content if isinstance(block, TextContent)]


def images(result: CallToolResult) -> list[ImageContent]:
    return [block for block in result.content if isinstance(block, ImageContent)]


async def test_registers_exactly_the_eight_tools(images_dir: Path) -> None:
    server = MCPServer("test")
    toolset(images_dir).register(server)
    listed = await server.list_tools()
    assert {tool.name for tool in listed} == TOOL_NAMES
    assert all(tool.description for tool in listed)
    image_tools = [tool for tool in listed if "image" in tool.input_schema["properties"]]
    assert {tool.name for tool in image_tools} == {"get_exif", "reverse_image_search", "view_reverse_image_result"}
    assert all(tool.input_schema["properties"]["image"]["description"] for tool in image_tools)


def test_case_image_resolves_a_bare_listed_name(images_dir: Path) -> None:
    assert CaseImages(images_dir).resolve("11_1.png") == images_dir / "11_1.png"


@pytest.mark.parametrize(
    "name",
    ["../outside.png", "sub/nested.png", "missing.png", "", ".", "..", "sub", "11_1.PNG", "11_1.png/"],
)
def test_case_image_rejects_anything_but_a_listed_name(images_dir: Path, name: str) -> None:
    with pytest.raises(ToolError, match="No case image"):
        CaseImages(images_dir).resolve(name)


def test_case_image_rejects_absolute_paths(images_dir: Path) -> None:
    with pytest.raises(ToolError):
        CaseImages(images_dir).resolve(str(images_dir / "11_1.png"))


async def test_image_tool_reports_a_bad_name_as_a_tool_error(images_dir: Path) -> None:
    with pytest.raises(ToolError, match="No case image"):
        await call(toolset(images_dir), "get_exif", image="../outside.png")


async def test_web_search_trims_rows(images_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [{"title": "T" * 500, "href": f"https://example.com/{i}", "body": "B" * 500} for i in range(10)]
    seen: list[str] = []
    monkeypatch.setattr(tools, "ddgs_text", lambda query: seen.append(query) or rows)
    results = await toolset(images_dir).web_search("eiffel tower")
    assert seen == ["eiffel tower"]
    assert len(results) == 10
    assert results[3] == {"title": "T" * 200, "url": "https://example.com/3", "snippet": "B" * 300}


async def test_web_search_without_results_is_an_error(images_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "ddgs_text", lambda query: [])
    with pytest.raises(ToolError, match="No web results"):
        await toolset(images_dir).web_search("nothing")


PAGE = """<html><head><title>Harbour Notes</title></head><body><nav>menu</nav>
<article><h1>Harbour Notes</h1><p>{body}</p></article></body></html>"""


async def test_visit_website_extracts_main_text(images_dir: Path) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = "The ferry leaves the harbour at dawn every Tuesday and returns by noon. " * 5
        return httpx.Response(200, html=PAGE.format(body=body))

    page = await toolset(images_dir, handler).visit_website("example.com/notes")
    assert str(requests[0].url) == "https://example.com/notes"
    assert requests[0].headers["user-agent"] == USER_AGENT
    assert page["title"] == "Harbour Notes"
    assert page["status_code"] == 200
    assert page["url"] == "https://example.com/notes"
    assert "ferry leaves the harbour" in page["content"]
    assert "menu" not in page["content"]


async def test_visit_website_caps_content(images_dir: Path) -> None:
    body = "Long harbour paragraph about tides and ferries. " * 400
    page = await toolset(images_dir, lambda r: httpx.Response(200, html=PAGE.format(body=body))).visit_website(
        "https://example.com"
    )
    assert page["content"].startswith("Harbour Notes\nLong harbour paragraph")
    assert "[truncated," in page["content"]
    assert len(page["content"]) < tools.PAGE_CHARS + 100


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(200, content=b"%PDF-1.7", headers={"content-type": "application/pdf"}), "not an HTML page"),
        (httpx.Response(404, html="<html><body><p>Gone</p></body></html>"), "HTTP 404: Gone"),
        (httpx.Response(200, html="<html><body></body></html>"), "No readable text"),
    ],
)
async def test_visit_website_failures_are_errors(images_dir: Path, response: httpx.Response, message: str) -> None:
    with pytest.raises(ToolError, match=message):
        await toolset(images_dir, lambda r: response).visit_website("https://example.com")


async def test_visit_website_transport_failure_is_an_error(images_dir: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("")

    with pytest.raises(ToolError, match="ConnectTimeout"):
        await toolset(images_dir, handler).visit_website("https://example.com")


NOMINATIM_PLACE = {
    "place_id": 1,
    "lat": "48.8582599",
    "lon": "2.2945006",
    "category": "man_made",
    "type": "tower",
    "importance": 0.7,
    "display_name": "Tour Eiffel, Paris, France",
    "address": {"man_made": "Tour Eiffel", "city": "Paris", "country": "France", "country_code": "fr"},
    "boundingbox": ["48.8574753", "48.8590453", "2.2933119", "2.2956897"],
}


async def test_geocode_shapes_places(images_dir: Path) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=[NOMINATIM_PLACE])

    places = await toolset(images_dir, handler).geocode("Eiffel Tower")
    params = parse_qs(requests[0].url.query.decode())
    assert params["q"] == ["Eiffel Tower"]
    assert params["format"] == ["jsonv2"]
    assert params["limit"] == ["5"]
    assert params["addressdetails"] == ["1"]
    assert requests[0].headers["user-agent"] == USER_AGENT
    assert places == [
        {
            "display_name": "Tour Eiffel, Paris, France",
            "lat": 48.8582599,
            "lng": 2.2945006,
            "category": "man_made",
            "type": "tower",
            "address": NOMINATIM_PLACE["address"],
            "boundingbox": {"south": 48.8574753, "north": 48.8590453, "west": 2.2933119, "east": 2.2956897},
        }
    ]


async def test_geocode_without_matches_is_an_error(images_dir: Path) -> None:
    with pytest.raises(ToolError, match="No place matches"):
        await toolset(images_dir, lambda r: httpx.Response(200, json=[])).geocode("Nowhere at all")


async def test_throttle_spaces_entries() -> None:
    throttle = Throttle(0.1)
    start = time.monotonic()
    for _ in range(3):
        async with throttle:
            pass
    assert time.monotonic() - start >= 0.2


def overpass_element(i: int) -> dict[str, Any]:
    return {
        "type": "way",
        "id": i,
        "center": {"lat": 1.0, "lon": 2.0},
        "nodes": list(range(50)),
        "geometry": [{"lat": 1.0, "lon": 2.0}] * 50,
        "tags": {"highway": "primary", "name": f"Road {i}"},
    }


async def test_overpass_truncates_and_trims_elements(images_dir: Path) -> None:
    bodies: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(parse_qs(request.content.decode())["data"][0])
        return httpx.Response(200, json={"elements": [overpass_element(i) for i in range(150)]})

    result = await toolset(images_dir, handler).overpass_query('way["highway"="primary"](1,2,3,4); out center;')
    assert bodies == ['[out:json][timeout:60];\nway["highway"="primary"](1,2,3,4); out center;']
    assert result["count"] == 150
    assert result["truncated"] is True
    assert len(result["elements"]) == 100
    assert result["elements"][7] == {
        "type": "way",
        "id": 7,
        "center": {"lat": 1.0, "lon": 2.0},
        "tags": {"highway": "primary", "name": "Road 7"},
    }
    assert "remark" not in result


async def test_overpass_keeps_settings_and_remark(images_dir: Path) -> None:
    bodies: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(parse_qs(request.content.decode())["data"][0])
        return httpx.Response(200, json={"elements": [{"type": "node", "id": 1, "lat": 1.0, "lon": 2.0}], "remark": "runtime error: timed out"})

    query = "[out:json][timeout:25];node(1);out;"
    result = await toolset(images_dir, handler).overpass_query(query)
    assert bodies == [query]
    assert result == {
        "count": 1,
        "truncated": False,
        "elements": [{"type": "node", "id": 1, "lat": 1.0, "lon": 2.0}],
        "remark": "runtime error: timed out",
    }


async def test_overpass_errors_are_reported(images_dir: Path) -> None:
    error_page = '<html><body><p>The data included...</p><p><strong style="color:#FF0000">Error</strong>: line 1: parse error</p></body></html>'
    with pytest.raises(ToolError, match="HTTP 400.*line 1: parse error"):
        await toolset(images_dir, lambda r: httpx.Response(400, html=error_page)).overpass_query("node(;")
    with pytest.raises(ToolError, match=r"\[out:json\]"):
        await toolset(images_dir, lambda r: httpx.Response(200, text="<osm/>")).overpass_query("[out:xml];node(1);out;")


async def test_get_exif_reads_tags_and_decimal_gps(images_dir: Path) -> None:
    result = await toolset(images_dir).get_exif("gps.jpg")
    assert isinstance(result, dict)
    assert result["image"] == "gps.jpg"
    assert result["tags"]["Make"] == "TestCam"
    assert result["tags"]["DateTimeOriginal"] == "2021:05:04 10:00:00"
    assert result["gps"]["GPSLatitudeRef"] == "S"
    assert result["location"]["lat"] == pytest.approx(-33.86)
    assert result["location"]["lng"] == pytest.approx(151.215)
    assert "ExifOffset" not in result["tags"] and "GPSInfo" not in result["tags"]


async def test_get_exif_without_metadata_says_so(images_dir: Path) -> None:
    assert await toolset(images_dir).get_exif("11_1.png") == "11_1.png has no EXIF metadata."


def lens_matches(count: int, page: str = "Page") -> list[dict[str, str]]:
    thumbnail = "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes((16, 12))).decode()
    return [{"title": f"{page} {i}", "url": f"https://example.com/{i}", "thumbnail": thumbnail} for i in range(count)]


async def test_reverse_image_search_lists_matches_without_images(
    images_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    searched: list[Path] = []
    monkeypatch.setattr(tools, "lens_search", lambda path: searched.append(path) or lens_matches(3))
    result = await call(toolset(images_dir), "reverse_image_search", image="11_1.png")
    assert searched == [images_dir / "11_1.png"]
    assert not images(result)
    assert [json.loads(text) for text in texts(result)] == [
        {"index": 0, "title": "Page 0", "url": "https://example.com/0"},
        {"index": 1, "title": "Page 1", "url": "https://example.com/1"},
        {"index": 2, "title": "Page 2", "url": "https://example.com/2"},
    ]


async def test_reverse_image_search_without_matches_is_an_error(
    images_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools, "lens_search", lambda path: [])
    with pytest.raises(ToolError, match="no matches"):
        await toolset(images_dir).reverse_image_search("11_1.png")


async def test_view_reverse_image_result_returns_image_content(
    images_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools, "lens_search", lambda path: lens_matches(3))
    result = await call(toolset(images_dir), "view_reverse_image_result", image="11_1.png", index=2)
    assert texts(result) == ["Result 2 for 11_1.png: Page 2\nhttps://example.com/2"]
    [image] = images(result)
    assert image.mime_type == "image/jpeg"
    assert PILImage.open(io.BytesIO(base64.b64decode(image.data))).size == (16, 12)


async def test_view_reverse_image_result_rejects_bad_indexes(
    images_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools, "lens_search", lambda path: lens_matches(3))
    with pytest.raises(ToolError, match="valid indexes are 0-2"):
        await toolset(images_dir).view_reverse_image_result("11_1.png", 3)


def test_lens_match_without_data_url_has_no_image() -> None:
    with pytest.raises(ToolError, match="no viewable thumbnail"):
        LensMatch(title="t", url="u", thumbnail="https://example.com/thumb.jpg").image()


def street_view_handler(search: Any, tile_requests: list[httpx.Request]) -> Handler:
    tile = jpeg_bytes((512, 512), "gray")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("SingleImageSearch"):
            return httpx.Response(200, json=search)
        tile_requests.append(request)
        return httpx.Response(200, content=tile, headers={"content-type": "image/jpeg"})

    return handler


async def test_street_view_returns_panorama_image(images_dir: Path) -> None:
    search = json.loads((FIXTURES / "streetview_search.json").read_text())
    tile_requests: list[httpx.Request] = []
    result = await call(
        toolset(images_dir, street_view_handler(search, tile_requests)), "street_view", lat=48.8584, lng=2.2945
    )
    [text] = texts(result)
    assert text.startswith("Panorama Xta4ugN_QRTIo3XDFLujgw at 48.858440, 2.294514, captured 2013-06, 0.005 km")
    assert len(tile_requests) == 7 * 4
    assert {parse_qs(r.url.query.decode())["cb_client"][0] for r in tile_requests} == {"apiv3"}
    assert {parse_qs(r.url.query.decode())["zoom"][0] for r in tile_requests} == {"3"}
    [image] = images(result)
    assert image.mime_type == "image/jpeg"
    assert PILImage.open(io.BytesIO(base64.b64decode(image.data))).size == (2048, 1024)


async def test_street_view_without_coverage_is_an_error(images_dir: Path) -> None:
    search = [[5, "generic", "Search returned no images."]]
    with pytest.raises(ToolError, match="No Street View panorama within 50 m"):
        await toolset(images_dir, street_view_handler(search, [])).street_view(0.0, -150.0)


async def test_street_view_unexpected_status_is_an_error(images_dir: Path) -> None:
    search = [[5, "generic", "GeoPhotoService.SingleImageSearch is decommissioned and turned down."]]
    with pytest.raises(ToolError, match="decommissioned"):
        await toolset(images_dir, street_view_handler(search, [])).street_view(1.0, 1.0)


def entries(root: Path) -> list[Path]:
    return sorted(root.rglob("*")) if root.exists() else []


def counting(*values: Any) -> tuple[Callable[[], Any], list[Any]]:
    calls: list[Any] = []

    async def perform() -> Any:
        value = values[len(calls)]
        calls.append(value)
        await asyncio.sleep(0)
        return value

    return perform, calls


async def offline(*_: Any) -> Any:
    raise AssertionError("replay touched the backend")


def test_cache_key_is_canonical(tmp_path: Path) -> None:
    cache = ToolCache(tmp_path, "record")
    assert cache.entry("http", {"a": 1, "b": {"x": 1, "y": 2}}) == cache.entry("http", {"b": {"y": 2, "x": 1}, "a": 1})
    assert cache.entry("http", {"a": 1}) != cache.entry("lens", {"a": 1})
    assert cache.entry("http", {"a": 1}) != cache.entry("http", {"a": "1"})
    assert cache.entry("lens", {"image": "1.jpg"}).parent == tmp_path / "lens"


async def test_http_key_ignores_headers_and_timeout(images_dir: Path) -> None:
    requests: list[httpx.Request] = []
    instance = toolset(images_dir, lambda r: requests.append(r) or httpx.Response(200, text="ok"), "record")
    await instance._request("GET", "https://example.com/a", params={"x": 1, "y": 2}, headers={"X-A": "1"}, timeout=5)
    await instance._request("GET", "https://example.com/a", params={"y": 2, "x": 1}, headers={"X-A": "2"}, timeout=9)
    assert len(requests) == 1
    await instance._request("GET", "https://example.com/a", params={"x": 1, "y": 3})
    await instance._request("POST", "https://example.com/a", data={"q": "1"})
    await instance._request("POST", "https://example.com/a", data={"q": "2"})
    assert len(requests) == 4


async def test_live_cache_never_touches_disk(tmp_path: Path) -> None:
    perform, calls = counting({"n": 1}, {"n": 2})
    cache = ToolCache(tmp_path / "cache", "live")
    assert [await cache.run("e", {}, perform) for _ in range(2)] == [{"n": 1}, {"n": 2}]
    assert not (tmp_path / "cache").exists()


async def test_record_stores_then_hits(tmp_path: Path) -> None:
    perform, calls = counting({"n": 1}, {"n": 2})
    cache = ToolCache(tmp_path, "record")
    assert [await cache.run("e", {"q": "x"}, perform) for _ in range(2)] == [{"n": 1}, {"n": 1}]
    assert len(calls) == 1
    [path] = entries(tmp_path / "e")
    assert path == cache.entry("e", {"q": "x"})
    assert json.loads(gzip.decompress(path.read_bytes())) == {"key": {"effect": "e", "inputs": {"q": "x"}}, "value": {"n": 1}}


async def test_replay_serves_hits_and_refuses_misses(tmp_path: Path) -> None:
    perform, _ = counting(["recorded"])
    await ToolCache(tmp_path, "record").run("lens", {"image": "1.jpg"}, perform)
    replay = ToolCache(tmp_path, "replay")
    assert await replay.run("lens", {"image": "1.jpg"}, offline) == ["recorded"]
    with pytest.raises(ToolError, match=r'Replay miss: no recorded lens call for {"image":"2.jpg"}'):
        await replay.run("lens", {"image": "2.jpg"}, offline)
    assert [p.name for p in entries(tmp_path / "lens")] == [replay.entry("lens", {"image": "1.jpg"}).name]


async def test_store_is_atomic_and_first_write_wins(tmp_path: Path) -> None:
    cache = ToolCache(tmp_path, "record")
    perform, calls = counting("first", "second")
    results = await asyncio.gather(*(cache.run("e", {}, perform) for _ in range(2)))
    assert calls == ["first", "second"]
    assert results == ["first", "first"]
    assert [p.suffixes for p in entries(tmp_path / "e")] == [[".json", ".gz"]]


async def refused() -> Any:
    raise ToolError("Request to https://example.com failed: ConnectTimeout")


async def test_record_keeps_tool_errors_but_not_crashes(tmp_path: Path) -> None:
    cache = ToolCache(tmp_path, "record")

    async def crashed() -> Any:
        raise RuntimeError("Reverse image search is unavailable")

    with pytest.raises(ToolError, match="^Request to https://example.com failed: ConnectTimeout$"):
        await cache.run("e", {"q": 1}, refused)
    with pytest.raises(ToolError, match="^Request to https://example.com failed: ConnectTimeout$"):
        await ToolCache(tmp_path, "replay").run("e", {"q": 1}, offline)
    with pytest.raises(RuntimeError):
        await cache.run("e", {"q": 2}, crashed)
    assert len(entries(tmp_path / "e")) == 1


async def test_record_retries_a_recorded_error_and_keeps_the_success(tmp_path: Path) -> None:
    cache = ToolCache(tmp_path, "record")
    with pytest.raises(ToolError):
        await cache.run("e", {"q": 1}, refused)
    perform, calls = counting("recovered")
    assert await cache.run("e", {"q": 1}, perform) == "recovered"
    assert await ToolCache(tmp_path, "replay").run("e", {"q": 1}, offline) == "recovered"
    assert calls == ["recovered"]
    assert len(entries(tmp_path / "e")) == 1


@pytest.mark.parametrize("status", [429, 503])
async def test_server_failures_are_recorded_as_retryable_errors(images_dir: Path, status: int) -> None:
    with pytest.raises(ToolError, match=f"HTTP {status}"):
        await toolset(images_dir, lambda r: httpx.Response(status, text="busy"), "record").visit_website("https://example.com")
    page = lambda r: httpx.Response(200, html=PAGE.format(body="The ferry leaves the harbour at dawn. " * 10))
    assert (await toolset(images_dir, page, "record").visit_website("https://example.com"))["status_code"] == 200


def raise_timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectTimeout("")


@pytest.mark.parametrize(
    ("handler", "message"),
    [
        (lambda r: httpx.Response(404, html="<html><body><p>Gone</p></body></html>"), "HTTP 404: Gone"),
        (raise_timeout, "failed: ConnectTimeout"),
    ],
    ids=["status", "transport"],
)
async def test_recorded_http_failures_replay_identically(images_dir: Path, handler: Handler, message: str) -> None:
    with pytest.raises(ToolError, match=message) as recorded:
        await toolset(images_dir, handler, "record").visit_website("https://example.com")
    with pytest.raises(ToolError) as replayed:
        await toolset(images_dir, offline, "replay").visit_website("https://example.com")
    assert str(replayed.value) == str(recorded.value)


async def test_cache_hits_skip_the_throttle(images_dir: Path) -> None:
    instance = toolset(images_dir, lambda r: httpx.Response(200, json=[NOMINATIM_PLACE]), "record")
    instance.throttles = {"nominatim.openstreetmap.org": Throttle(0.3)}
    await instance.geocode("Eiffel Tower")
    start = time.monotonic()
    await instance.geocode("Eiffel Tower")
    assert time.monotonic() - start < 0.1
    await instance.geocode("Tour Eiffel")
    assert time.monotonic() - start >= 0.25


def backend(search: Any) -> Handler:
    street_view = street_view_handler(search, [])

    def handler(request: httpx.Request) -> httpx.Response:
        match request.url.host:
            case "nominatim.openstreetmap.org":
                return httpx.Response(200, json=[NOMINATIM_PLACE])
            case "overpass-api.de":
                return httpx.Response(200, json={"elements": [overpass_element(i) for i in range(3)]})
            case "example.com":
                return httpx.Response(200, html=PAGE.format(body="The ferry leaves the harbour at dawn. " * 10))
            case _:
                return street_view(request)

    return handler


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("web_search", {"query": "eiffel tower"}),
        ("visit_website", {"url": "example.com/notes"}),
        ("geocode", {"query": "Eiffel Tower"}),
        ("overpass_query", {"query": "way(1);out center;"}),
        ("reverse_image_search", {"image": "11_1.png"}),
        ("view_reverse_image_result", {"image": "11_1.png", "index": 1}),
        ("street_view", {"lat": 48.8584, "lng": 2.2945}),
    ],
)
async def test_replay_reproduces_each_tool_offline(
    images_dir: Path, monkeypatch: pytest.MonkeyPatch, name: str, arguments: dict[str, Any]
) -> None:
    stubbed = backend(json.loads((FIXTURES / "streetview_search.json").read_text()))
    monkeypatch.setattr(tools, "ddgs_text", lambda query: [{"title": "T", "href": "https://example.com", "body": "B"}])
    monkeypatch.setattr(tools, "lens_search", lambda path: lens_matches(3))
    live = await call(toolset(images_dir, stubbed), name, **arguments)
    recorded = await call(toolset(images_dir, stubbed, "record"), name, **arguments)
    monkeypatch.setattr(tools, "ddgs_text", offline)
    monkeypatch.setattr(tools, "lens_search", offline)
    replayed = await call(toolset(images_dir, offline, "replay"), name, **arguments)
    assert replayed.content == recorded.content == live.content
    assert not replayed.is_error


async def test_replay_miss_is_a_tool_error(images_dir: Path) -> None:
    with pytest.raises(ToolError, match="Replay miss: no recorded http call"):
        await toolset(images_dir, offline, "replay").geocode("Nowhere")


async def test_view_reverse_image_result_reuses_the_recorded_search(
    images_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    searches = iter([lens_matches(3, "First"), lens_matches(3, "Second")])
    monkeypatch.setattr(tools, "lens_search", lambda path: next(searches))
    instance = toolset(images_dir, cache="record")
    listed = await instance.reverse_image_search("11_1.png")
    text, _ = await instance.view_reverse_image_result("11_1.png", 2)
    assert listed[2]["title"] == "First 2"
    assert text == "Result 2 for 11_1.png: First 2\nhttps://example.com/2"


@pytest.fixture
def live(tmp_path: Path) -> OsintToolset:
    (tmp_path / "images").mkdir()
    return toolset(tmp_path / "images")


@pytest.mark.live
async def test_live_web_search(live: OsintToolset) -> None:
    assert len(await live.web_search("Eiffel Tower height")) > 0


@pytest.mark.live
async def test_live_visit_website(live: OsintToolset) -> None:
    page = await live.visit_website("https://en.wikipedia.org/wiki/Eiffel_Tower")
    assert "Eiffel" in page["content"]


@pytest.mark.live
async def test_live_geocode(live: OsintToolset) -> None:
    places = await live.geocode("Eiffel Tower, Paris")
    assert places[0]["lat"] == pytest.approx(48.858, abs=0.01)


@pytest.mark.live
async def test_live_overpass(live: OsintToolset) -> None:
    result = await live.overpass_query('node["amenity"="cafe"](around:500,48.8584,2.2945); out;')
    assert result["count"] > 0


@pytest.mark.live
async def test_live_street_view(live: OsintToolset) -> None:
    result = await live.street_view(48.8584, 2.2945)
    assert isinstance(result[1], tools.Image)


@pytest.mark.live
@pytest.mark.skipif(not (shutil.which("google-chrome") or shutil.which("chromium")), reason="needs Chrome")
async def test_live_reverse_image_search(images_dir: Path) -> None:
    assert await toolset(images_dir).reverse_image_search("11_1.png")
