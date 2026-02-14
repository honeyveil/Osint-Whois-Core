import base64
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path, PurePosixPath

from PIL import Image, ImageOps

MAX_SIDE = 2048
JPEG_QUALITY = 90


@dataclass(frozen=True)
class ImageDir:
    path: Path

    def resolve(self, listed: str) -> str:
        listed_path = PurePosixPath(listed)
        if listed_path.parent != PurePosixPath("images"):
            raise ValueError(f"image {listed!r} is not under images/")
        wanted = listed_path.name.lower()
        match [p.name for p in self.path.iterdir() if p.name.lower() == wanted]:
            case [name]:
                return name
            case []:
                raise ValueError(f"image {listed!r} has no file in {self.path}")
            case names:
                raise ValueError(f"image {listed!r} matches several files: {sorted(names)}")

    def data_url(self, name: str) -> str:
        with Image.open(self.path / name) as image:
            upright = ImageOps.exif_transpose(image).convert("RGB")
        upright.thumbnail((MAX_SIDE, MAX_SIDE))
        buffer = BytesIO()
        upright.save(buffer, format="JPEG", quality=JPEG_QUALITY)
        return f"data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}"
