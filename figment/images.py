import io

import numpy as np
from PIL import Image, ImageFilter

GREY = (205, 205, 205, 255)
Image.MAX_IMAGE_PIXELS = 80_000_000


def png(img: Image.Image) -> bytes:
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()


def from_bytes(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.load()
    return img


def has_cutout(img: Image.Image) -> bool:
    """True when the alpha really removes a background. Qwen returns RGBA even for opaque pictures."""
    if img.mode != "RGBA":
        return False
    return float((np.asarray(img.getchannel("A")) < 128).mean()) > 0.02


def flatten(img: Image.Image, colour=GREY) -> Image.Image:
    if img.mode != "RGBA":
        return img.convert("RGB")
    bg = Image.new("RGBA", img.size, colour)
    bg.alpha_composite(img)
    return bg.convert("RGB")


def tidy(img: Image.Image) -> Image.Image:
    """RGBA only when there is a real cut-out, otherwise RGB."""
    if img.mode not in ("RGBA", "LA", "PA", "P"):
        return img.convert("RGB")
    img = img.convert("RGBA")
    return img if has_cutout(img) else flatten(img, (255, 255, 255, 255))


def apply_mask(img: Image.Image, mask: Image.Image) -> Image.Image:
    """Cut out with a mask, pulled in one pixel so no background colour is left on the edge."""
    out = img.convert("RGB").convert("RGBA")
    out.putalpha(mask.convert("L").resize(img.size, Image.LANCZOS).filter(ImageFilter.MinFilter(3)))
    return out


def bbox(img: Image.Image):
    return img.getchannel("A").point(lambda v: 255 if v > 127 else 0).getbbox()


def crop_to_subject(img: Image.Image, pad: int = 24) -> Image.Image:
    b = bbox(img)
    if not b:
        return img
    return img.crop((max(0, b[0] - pad), max(0, b[1] - pad), min(img.width, b[2] + pad), min(img.height, b[3] + pad)))


def square(img: Image.Image, size: int | None = 1024, pad: float = 1.1, height_share: float | None = None, alpha: bool = False):
    """Centre the cut-out on a black square, as Pixal3D expects. Returns (image, subject height / square side).

    height_share scales side and back views so the subject is as tall as in the front view. size None keeps the
    picture's own resolution, within 1024 to 3072. alpha keeps the transparency instead of the black."""
    b = bbox(img)
    if not b:
        raise ValueError("The picture has no visible subject after the cut-out.")
    w, h = b[2] - b[0], b[3] - b[1]
    side = max(w, h) * pad
    if height_share:
        side = max(h / height_share, w)
    side = int(round(side))
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    layer = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    layer.paste(img, (int(round(side / 2 - cx)), int(round(side / 2 - cy))))
    size = size or min(3072, max(1024, side // 8 * 8))
    out = layer if alpha else flatten(layer, (0, 0, 0, 255))
    return out.resize((size, size), Image.LANCZOS), h / side


def soft_mask(mask: Image.Image, size, feather: int = 12) -> Image.Image:
    m = mask.convert("L").resize(size)
    return m.filter(ImageFilter.MaxFilter(2 * feather + 1)).filter(ImageFilter.GaussianBlur(feather / 2))


def keep_outside(original: Image.Image, edited: Image.Image, mask: Image.Image) -> Image.Image:
    """Restore the original, including its transparency, everywhere the user did not paint."""
    return Image.composite(edited.convert(original.mode).resize(original.size, Image.LANCZOS), original, soft_mask(mask, original.size))


def focus_box(mask: Image.Image, scale: float = 2.5, smallest: int = 384) -> tuple[int, int, int, int]:
    """A square around the painted area, big enough to give the model context, inside the picture."""
    b = mask.getbbox()
    w, h = mask.size
    side = int(min(max(max(b[2] - b[0], b[3] - b[1]) * scale, smallest), w, h))
    if max(b[2] - b[0], b[3] - b[1]) > side * 0.8:
        return 0, 0, w, h
    x = min(max(0, (b[0] + b[2]) // 2 - side // 2), w - side)
    y = min(max(0, (b[1] + b[3]) // 2 - side // 2), h - side)
    return x, y, x + side, y + side


def silhouette_iou(a: Image.Image, b: Image.Image) -> float:
    x, y = (np.asarray(i.convert("L").resize((512, 512))) > 6 for i in (a, b))
    union = (x | y).sum()
    return float((x & y).sum() / union) if union else 0.0
