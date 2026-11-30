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
