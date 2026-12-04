"""GLB base-colour replacement and colour transfer from projected texels to unseen ones."""
import io, json, struct
import numpy as np
from PIL import Image


def read_glb(path):
    d = open(path, "rb").read()
    n = struct.unpack("<I", d[12:16])[0]
    return json.loads(d[20:20 + n]), d[28 + n:]


def base_image_index(j):
    mat = j["materials"][0]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    return j["textures"][mat]["source"]


def get_base(path):
    j, b = read_glb(path)
    v = j["bufferViews"][j["images"][base_image_index(j)]["bufferView"]]
    o = v.get("byteOffset", 0)
    return Image.open(io.BytesIO(b[o:o + v["byteLength"]])).convert("RGB")


def base_png(glb: bytes) -> bytes:
    """The base-colour texture of a GLB, as PNG bytes."""
    n = struct.unpack("<I", glb[12:16])[0]
    j, b = json.loads(glb[20:20 + n]), glb[28 + n:]
    img = j["images"][base_image_index(j)]
    v = j["bufferViews"][img["bufferView"]]
    data = b[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]]
    if img.get("mimeType") == "image/png":
        return data
    out = io.BytesIO()
    Image.open(io.BytesIO(data)).save(out, "PNG")
    return out.getvalue()


def replace_base(path, img, dst):
    j, b = read_glb(path)
    idx = base_image_index(j)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    target = j["images"][idx]["bufferView"]
    j["images"][idx]["mimeType"] = "image/png"
    out = bytearray()
    for i, v in enumerate(j["bufferViews"]):
        o = v.get("byteOffset", 0)
        chunk = buf.getvalue() if i == target else b[o:o + v["byteLength"]]
        out += b"\0" * (-len(out) % 4)
        v["byteOffset"] = len(out)
        v["byteLength"] = len(chunk)
        out += chunk
    out += b"\0" * (-len(out) % 4)
    j["buffers"][0]["byteLength"] = len(out)
    js = json.dumps(j, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    with open(dst, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(out)))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(out), 0x004E4942) + bytes(out))


HUE_SHIFT = 0.35


def to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def _box(x, r, axis):
    pad = [(r + 1, r) if a == axis else (0, 0) for a in range(x.ndim)]
    c = np.cumsum(np.pad(x, pad, mode="edge"), axis=axis)
    n = c.shape[axis]
    return (np.take(c, range(2 * r + 1, n), axis=axis) - np.take(c, range(0, n - 2 * r - 1), axis=axis)) / (2 * r + 1)


def blur(x, sigma):
    """Close to a Gaussian blur of a 2D array: three box passes each way."""
    r = max(1, round(sigma * 0.9))
    x = x.astype(np.float64)
    for _ in range(3):
        x = _box(_box(x, r, 0), r, 1)
    return x


def masked_blur(x, m, sigma):
    """Blur each channel using only the pixels in m, so the background does not bleed in."""
    w = blur(m, sigma) + 1e-6
    return np.stack([blur(x[..., c] * m, sigma) / w for c in range(x.shape[-1])], -1)


def remove_lighting(photo: Image.Image, render: Image.Image, mask: Image.Image, strength: float = 1.0) -> Image.Image:
    """The picture's fine detail over the model's own broad colours.

    Pixal3D's texture is close to plain surface colour, while a picture has light and shadow painted in. Each pixel
    keeps its brightness relative to its blurred surroundings (the detail), and the blurred surroundings come from
    the model rendered from the picture's camera. Painted shading smaller than the blur stays."""
    size = photo.size
    rgb = to_linear(np.asarray(photo.convert("RGB"), np.float32) / 255)
    model = to_linear(np.asarray(render.convert("RGB").resize(size, Image.BICUBIC), np.float32) / 255)
    m = np.asarray(mask.convert("L").resize(size), np.float32) > 127
    if photo.mode == "RGBA":
        m &= np.asarray(photo.getchannel("A")) > 127
    if m.sum() < 1000 or strength <= 0:
        return photo
    m = m.astype(np.float32)
    sigma = max(2.0, 0.008 * max(size))
    lp, lm = np.log(rgb + 1e-3), np.log(model + 1e-3)
    shift = masked_blur(lm, m, sigma) - masked_blur(lp, m, sigma)
    # Light changes brightness far more than hue. A big hue difference is more likely Pixal3D guessing the colour
    # wrong (glass comes out white), so the hue may only move a little.
    level = shift.mean(-1, keepdims=True)
    shift = level + np.clip(shift - level, -HUE_SHIFT, HUE_SHIFT)
    out =np.where(m[..., None] > 0, np.exp(lp + strength * shift) - 1e-3, rgb)
    img = Image.fromarray((to_srgb(out) * 255 + 0.5).astype(np.uint8))
    if photo.mode == "RGBA":
        img.putalpha(photo.getchannel("A"))
    return img


def kmeans(x, k=24, it=12, seed=0):
    r = np.random.default_rng(seed)
    c = x[r.choice(len(x), k, replace=False)].copy()
    for _ in range(it):
        a = ((x[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        for i in range(k):
            if (a == i).any():
                c[i] = x[a == i].mean(0)
    return c


def transfer(orig, proj, conf, lo=0.35, hi=0.65, k=24):
    """Texels the photo saw take the photo; the rest take their own texture shifted by the mean shift of
    similarly coloured texels that were seen. conf ramps between the two so there is no hard seam."""
    o = np.asarray(orig, np.float32)
    p = np.asarray(proj.resize(orig.size), np.float32)
    c = np.asarray(conf.convert("L").resize(orig.size), np.float32) / 255
    seen = c > hi
    if seen.sum() < 2000:
        return orig, 0.0
    r = np.random.default_rng(0)
    idx = np.flatnonzero(seen)
    idx = r.choice(idx, min(20000, len(idx)), replace=False)
    so, sp = o.reshape(-1, 3)[idx], p.reshape(-1, 3)[idx]
    cen = kmeans(so, k)
    a = ((so[:, None] - cen[None]) ** 2).sum(-1).argmin(1)
    shift = np.stack([np.median(sp[a == i] - so[a == i], axis=0) if (a == i).sum() > 20 else np.zeros(3) for i in range(k)])
    flat = o.reshape(-1, 3)
    out = np.empty_like(flat)
    for s in range(0, len(flat), 400000):
        x = flat[s:s + 400000]
        d = ((x[:, None] - cen[None]) ** 2).sum(-1)
        w = np.exp(-(d - d.min(1, keepdims=True)) / 400.0)
        out[s:s + 400000] = x + (w[..., None] * shift[None]).sum(1) / w.sum(1, keepdims=True)
    out = out.reshape(o.shape)
    t = np.clip((c - lo) / (hi - lo), 0, 1)[..., None]
    return Image.fromarray(np.clip(out * (1 - t) + p * t, 0, 255).astype(np.uint8)), float(seen.mean())
