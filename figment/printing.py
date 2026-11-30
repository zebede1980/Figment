"""GLB to a print-ready STL: real size in mm, Z up, specks removed, optional base, and a check for thin parts."""
import io
import math
import struct
from pathlib import Path

import numpy as np

from . import colour

TYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
WIDTH = {"SCALAR": 1, "VEC3": 3}
STEPS = 5  # voxels across the minimum thickness
MAX_VOXELS = 400_000_000
BASE_MM = 3.0
SINK_MM = 0.5
LONG = 5  # thin regions longer than this many minimum thicknesses are likely to snap
SPECK = 0.03  # pieces smaller than this share of the model's diagonal are specks


def read_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and triangles of every primitive, with the copies made by UV seams welded back together."""
    j, b = colour.read_glb(path)

    def accessor(i):
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        n = WIDTH[a["type"]]
        x = np.frombuffer(b, TYPES[a["componentType"]], a["count"] * n, v.get("byteOffset", 0) + a.get("byteOffset", 0))
        return x.reshape(-1, n) if n > 1 else x

    verts, tris, offset = [], [], 0
    for m in j["meshes"]:
        for p in m["primitives"]:
            v = accessor(p["attributes"]["POSITION"]).astype(np.float64)
            verts.append(v)
            tris.append(accessor(p["indices"]).reshape(-1, 3).astype(np.int64) + offset)
            offset += len(v)
    return weld(np.concatenate(verts), np.concatenate(tris))


def weld(v, t):
    w, inv = np.unique(np.round(v, 6), axis=0, return_inverse=True)
    t = inv.ravel()[t]
    return w, t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]


def connected(n: int, edges: np.ndarray) -> np.ndarray:
    """A group label per node: the smallest node number it can reach."""
    label = np.arange(n)
    while len(edges):
        m = np.minimum(label[edges[:, 0]], label[edges[:, 1]])
        before = label.copy()
        np.minimum.at(label, edges[:, 0], m)
        np.minimum.at(label, edges[:, 1], m)
        label = label[label]
        if (label == before).all():
            break
    return label


def drop_specks(v, t):
    label = connected(len(v), np.concatenate([t[:, :2], t[:, 1:]]))[t[:, 0]]
    whole = np.linalg.norm(np.ptp(v[t.ravel()], axis=0))
    keep, dropped, pieces = np.zeros(len(t), bool), 0, 0
    for g in np.unique(label):
        mine = label == g
        if np.linalg.norm(np.ptp(v[t[mine].ravel()], axis=0)) < SPECK * whole:
            dropped += 1
        else:
            keep |= mine
            pieces += 1
    return t[keep], dropped, pieces


def edge_faults(t) -> tuple[int, int]:
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    _, n = np.unique(e, axis=0, return_counts=True)
    return int((n == 1).sum()), int((n > 2).sum())


def stand_up(v, t, height_mm):
    """glTF is Y up and unitless; printers want Z up in mm, standing on z = 0 and centred."""
    v = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=1)
    used = v[np.unique(t)]
    lo, hi = used.min(0), used.max(0)
    if hi[2] - lo[2] <= 0:
        raise ValueError("The model has no height.")
    return (v - [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]) * (height_mm / (hi[2] - lo[2]))


def join(solids):
    v, t, n = [], [], 0
    for a, b in solids:
        v.append(a)
        t.append(b + n)
        n += len(a)
    return np.concatenate(v), np.concatenate(t)


def add_base(v, t, height_mm, segments=96):
    """A disc under the feet. It overlaps the model slightly so the slicer fuses them."""
    used = v[np.unique(t)]
    feet = used[used[:, 2] < height_mm * 0.04][:, :2]
    centre = (feet.min(0) + feet.max(0)) / 2
    radius = max(np.linalg.norm(feet - centre, axis=1).max() + height_mm * 0.04, height_mm * 0.15)
    a = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    ring = np.stack([centre[0] + radius * np.cos(a), centre[1] + radius * np.sin(a)], axis=1)
    disc = np.concatenate([np.c_[ring, np.zeros(segments)], np.c_[ring, np.full(segments, BASE_MM)],
                           [[*centre, 0.0], [*centre, BASE_MM]]])
    i, k, bottom, top = np.arange(segments), np.roll(np.arange(segments), -1), 2 * segments, 2 * segments + 1
    faces = np.concatenate([np.stack([np.full(segments, bottom), k, i], 1), np.stack([np.full(segments, top), i + segments, k + segments], 1),
                            np.stack([i, k, k + segments], 1), np.stack([i, k + segments, i + segments], 1)])
    figure = v + [0, 0, BASE_MM - SINK_MM]
    return np.concatenate([figure, disc]), np.concatenate([t, faces + len(v)])


def voxels(v, t, pitch, pad):
    """Solid voxels by winding number, so overlapping solids merge and inner cavities stay empty."""
    lo = v[np.unique(t)].min(0) - pad * pitch
    n = np.ceil((v[np.unique(t)].max(0) + pad * pitch - lo) / pitch).astype(int) + 1
    diff = np.zeros(n, np.int8)
    # off-centre sampling keeps columns from landing exactly on an edge
    origin = lo + pitch * np.array([0.50031, 0.49963, 0.5])
    p = (v - origin) / pitch
    for s in range(0, len(t), 100_000):
        q = p[t[s:s + 100_000]]
        x0, y0 = (np.ceil(q[:, :, k].min(1)).astype(int) for k in (0, 1))
        w, h = (np.floor(q[:, :, k].max(1)).astype(int) - o + 1 for k, o in ((0, x0), (1, y0)))
        count = np.maximum(w, 0) * np.maximum(h, 0)
        which = np.repeat(np.arange(len(q)), count)
        if not len(which):
            continue
        nth = np.arange(len(which)) - np.repeat(np.cumsum(count) - count, count)
        ix, iy = x0[which] + nth % w[which], y0[which] + nth // w[which]
        a, b, c = q[which, 0], q[which, 1], q[which, 2]
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        ok = area != 0
        area = np.where(ok, area, 1)
        u = ((b[:, 0] - ix) * (c[:, 1] - iy) - (b[:, 1] - iy) * (c[:, 0] - ix)) / area
        r = ((c[:, 0] - ix) * (a[:, 1] - iy) - (c[:, 1] - iy) * (a[:, 0] - ix)) / area
        ok &= (u >= 0) & (r >= 0) & (u + r <= 1)
        z = np.ceil(u * a[:, 2] + r * b[:, 2] + (1 - u - r) * c[:, 2]).astype(int)
        np.add.at(diff, (ix[ok], iy[ok], z[ok]), np.where(area[ok] > 0, -1, 1).astype(np.int8))
    return np.cumsum(diff, axis=2, dtype=np.int8) > 0, origin


def ball(r: int):
    g = np.mgrid[-r:r + 1, -r:r + 1, -r:r + 1].reshape(3, -1).T
    return g[(g**2).sum(1) <= r * r + 0.5]


def spread(a, offsets, grow: bool):
    """Dilate (grow) or erode a boolean grid. The grid is padded, so nothing reaches its border."""
    out = a.copy()
    for d in offsets:
        if not d.any():
            continue
        src = tuple(slice(max(0, -k), a.shape[i] - max(0, k)) for i, k in enumerate(d))
        dst = tuple(slice(max(0, k), a.shape[i] - max(0, -k)) for i, k in enumerate(d))
        if grow:
            out[dst] |= a[src]
        else:
            out[dst] &= a[src]
    return out


def grid_for(v, t, min_mm) -> tuple[float, int]:
    """Voxel pitch and ball radius for testing min_mm. Radius 0 means the model is too big to test that finely."""
    size = np.ptp(v[np.unique(t)], axis=0)
    pitch = max(min_mm / STEPS, (np.prod(size) * 1.2 / MAX_VOXELS) ** (1 / 3))
    return pitch, int((min_mm / pitch - 1) // 2)


def thin_parts(v, t, min_mm):
    """Where the solid is thinner than min_mm. Corners and surface bumps on thick parts don't count.

    Long regions ("weak") are likely to snap; short ones ("tips") are ends of hair, claws, horns and the like."""
    pitch, r = grid_for(v, t, min_mm)
    if r < 1:
        return None
    solid, origin = voxels(v, t, pitch, pad=3 * r + 4)
    b = ball(r)
    near = spread(spread(solid, b, False), b, True)
    for _ in range(math.ceil(min_mm / pitch / r)):
        near = spread(near, b, True)
    at = np.argwhere(solid & ~near)
    volume = float(solid.sum()) * pitch**3
    weak, tips = regions(at * pitch + origin, 2 * min_mm, LONG * min_mm)
    return {"volume_cm3": round(volume / 1000, 2), "share": len(at) / max(1, int(solid.sum())), "areas": len(weak) + len(tips),
            "weak": weak, "tips": tips}


def regions(points, cell, long_mm):
    """Split thin points into separate regions, longest first, ignoring stray voxels."""
    if not len(points):
        return [], []
    cells, inv = np.unique(np.floor(points / cell).astype(int), axis=0, return_inverse=True)
    inv = inv.ravel()
    index = {tuple(c): i for i, c in enumerate(cells)}
    edges = [(i, index[q]) for i, c in enumerate(cells) for d in np.ndindex(3, 3, 3)
             if (q := tuple(c + np.array(d) - 1)) in index and index[q] > i]
    label = connected(len(cells), np.array(edges, int).reshape(-1, 2))[inv]
    order = np.argsort(label, kind="stable")
    parts = np.split(points[order], np.flatnonzero(np.diff(label[order])) + 1)
    found = sorted(((float(np.linalg.norm(np.ptp(p, axis=0))), p) for p in parts if len(p) >= STEPS**2), key=lambda x: -x[0])
    return [p for n, p in found if n >= long_mm], [p for n, p in found if n < long_mm]


def stl(v, t) -> bytes:
    tri = v[t].astype("<f4")
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    rec = np.zeros(len(t), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"], rec["v"] = normal / np.where(length == 0, 1, length), tri
    out = io.BytesIO()
    out.write(b"Figment".ljust(80, b" "))
    out.write(struct.pack("<I", len(t)))
    out.write(rec.tobytes())
    return out.getvalue()


def sample(parts, most):
    p = np.concatenate(parts) if parts else np.empty((0, 3))
    if len(p) > most:
        p = p[np.random.default_rng(0).choice(len(p), most, replace=False)]
    return np.round(p, 2).tolist()


def prepare(path: Path, height_mm: float, min_mm: float, base: bool, thicken: bool = False, fill: bool = False,
            bridge_mm: float = 10.0) -> tuple[bytes, dict, dict]:
    """Returns the STL, a report, and sample points on the thin parts (mm, Z up).

    Triangles are in order: figure, added material, base. The report gives the count of each."""
    from . import fixes

    v, t = read_mesh(path)
    t, dropped, pieces = drop_specks(v, t)
    open_edges, shared_edges = edge_faults(t)
    v = stand_up(v, t, height_mm)
    solids = [(v, t)]
    figure = len(t)
    before = thin_parts(*(add_base(v, t, height_mm) if base else (v, t)), min_mm) if thicken or fill else None
    filled = thickened = 0
    if fill and (extra := fixes.fill(v, t, bridge_mm)):
        solids.append(extra)
        filled = len(extra[1])
        v, t = join(solids)
    if thicken and (extra := fixes.thicken(v, t, min_mm)):
        solids.append(extra)
        thickened = len(extra[1])
        v, t = join(solids)
    added = len(t) - figure
    if base:
        v, t = add_base(v, t, height_mm)
    thin = thin_parts(v, t, min_mm)
    report = {"height_mm": height_mm, "min_mm": min_mm, "base": base, "size_mm": np.round(np.ptp(v[np.unique(t)], axis=0), 1).tolist(),
              "triangles": len(t), "parts": [figure, added, len(t) - figure - added], "filled": bool(filled), "thickened": bool(thickened),
              "asked": {"thicken": thicken, "fill": fill}, "pieces": pieces, "specks_removed": dropped, "open_edges": open_edges,
              "shared_edges": shared_edges, "added_faults": sum(sum(edge_faults(e[1])) for e in solids[1:]), "volume_cm3": thin and thin["volume_cm3"], "thin_share": thin and round(thin["share"], 4),
              "weak": thin and len(thin["weak"]), "tips": thin and len(thin["tips"]),
              "weak_before": before and len(before["weak"]), "tips_before": before and len(before["tips"]),
              "volume_before_cm3": before and before["volume_cm3"]}
    points = {"weak": sample(thin["weak"], 2500), "tips": sample(thin["tips"], 800)} if thin else {"weak": [], "tips": []}
    return stl(v, t), report, points
