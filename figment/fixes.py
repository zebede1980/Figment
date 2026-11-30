"""Print fixes. Each makes extra closed solids that overlap the model, so its own surface is left untouched
and the slicer fuses them."""
import math

import numpy as np

from . import printing as pr

CORNERS = np.array(list(np.ndindex(2, 2, 2)))
EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.abs(CORNERS[a] - CORNERS[b]).sum() == 1]
LAYERS = 6
MANY = 1_000_000  # more triangles than this and the added material is meshed at half resolution


def surface(solid: np.ndarray, origin, pitch: float):
    """A smooth closed surface around a boolean grid (surface nets on a lightly blurred copy)."""
    f = np.pad(solid, 2).astype(np.uint8)
    for axis in range(3):
        f = np.moveaxis(f, axis, 0)
        g = f.copy()
        g[1:] += f[:-1]
        g[:-1] += f[1:]
        f = np.moveaxis(g, 0, axis)
    inside = f > 13
    n = np.array(inside.shape) - 1
    count = sum(inside[tuple(slice(c, c + k) for c, k in zip(corner, n))].astype(np.uint8) for corner in CORNERS)
    cells = np.argwhere((count > 0) & (count < 8))
    del count
    if not len(cells):
        return np.empty((0, 3)), np.empty((0, 3), int)
    value = np.stack([f[tuple((cells + c).T)] for c in CORNERS], 1).astype(np.float32) - 13.5
    total, hits = np.zeros((len(cells), 3)), np.zeros((len(cells), 1))
    for a, b in EDGES:
        cross = (value[:, a] > 0) != (value[:, b] > 0)
        w = (value[cross, a] / (value[cross, a] - value[cross, b]))[:, None]
        total[cross] += CORNERS[a] + w * (CORNERS[b] - CORNERS[a])
        hits[cross] += 1
    verts = (cells + total / hits - 2) * pitch + origin

    def flat(c):
        return (c[:, 0] * n[1] + c[:, 1]) * n[2] + c[:, 2]

    keys = flat(cells)  # argwhere order, so already sorted
    faces = []
    for axis in range(3):
        lo = tuple(slice(None, -1) if i == axis else slice(None) for i in range(3))
        hi = tuple(slice(1, None) if i == axis else slice(None) for i in range(3))
        at = np.argwhere(inside[lo] != inside[hi])
        outward = inside[lo][tuple(at.T)]
        u, w = np.eye(3, dtype=int)[(axis + 1) % 3], np.eye(3, dtype=int)[(axis + 2) % 3]
        quad = np.stack([np.searchsorted(keys, flat(at - s)) for s in (u + w, w, 0 * u, u)], 1)
        quad[~outward] = quad[~outward][:, ::-1]
        faces += [quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]]
    return verts, np.concatenate(faces)


def mesh(solid, origin, pitch):
    """surface(), tidied: closing joins voxels that only touch at an edge, and big results are made coarser."""
    one = pr.ball(1)
    grid = np.pad(solid, 2)
    grid = pr.spread(pr.spread(grid, one, True), one, False)
    origin = origin - 2 * pitch
    v, t = surface(grid, origin, pitch)
    if len(t) > MANY:
        n = np.array(grid.shape) // 2 * 2
        g = grid[:n[0], :n[1], :n[2]].reshape(n[0] // 2, 2, n[1] // 2, 2, n[2] // 2, 2)
        v, t = surface(g.sum(axis=(1, 3, 5)) >= 2, origin + pitch / 2, pitch * 2)
    return v, t


def thin_core(solid, r, pitch, min_mm):
    """The thin parts, plus the thin neck joining each to whatever thick part it hangs from."""
    b = pr.ball(r)
    thick = pr.spread(pr.spread(solid, b, False), b, True)
    steps = math.ceil(min_mm / pitch / r)
    near = thick
    for _ in range(steps):
        near = pr.spread(near, b, True)
    thin = solid & ~near
    if not thin.any():
        return thin, thin
    reach = thin
    for _ in range(steps + 1):
        reach = pr.spread(reach, b, True)
    return thin, solid & ~thick & reach


def thicken(v, t, min_mm):
    """Extra material around parts thinner than min_mm, one voxel layer at a time until they are thick enough."""
    pitch, r = pr.grid_for(v, t, min_mm)
    if r < 1:
        return None
    solid, origin = pr.voxels(v, t, pitch, pad=3 * r + LAYERS + 4)
    one = pr.ball(1)
    added = np.zeros_like(solid)
    for _ in range(LAYERS):
        thin, core = thin_core(solid | added, r, pitch, min_mm)
        if not thin.any():
            break
        added |= pr.spread(core, one, True)
    if not added.any():
        return None
    # one more layer allows for the rounding that smoothing the surface takes off
    added = pr.spread(added, one, True)
    lo, hi = np.argwhere(added).min(0), np.argwhere(added).max(0) + 1
    return mesh(added[tuple(slice(a, b) for a, b in zip(lo, hi))], origin + lo * pitch, pitch)


def flood(open_cells):
    """Cells reachable from the corner of the grid, spreading through open_cells."""
    reached = np.zeros_like(open_cells)
    reached[0, 0, 0] = True
    while True:
        before = int(reached.sum())
        for axis in range(3):
            r, o = np.moveaxis(reached, axis, 0), np.moveaxis(open_cells, axis, 0)
            for i in range(1, len(r)):
                r[i] |= r[i - 1] & o[i]
            for i in range(len(r) - 2, -1, -1):
                r[i] |= r[i + 1] & o[i]
        if int(reached.sum()) == before:
            return reached


def fill(v, t, bridge_mm):
    """Solid infill for hollow parts. Openings up to bridge_mm wide count as closed."""
    height = np.ptp(v[np.unique(t)][:, 2])
    pitch = max(height / 260, 0.15)
    k = max(0, math.ceil(bridge_mm / 2 / pitch))
    solid, origin = pr.voxels(v, t, pitch, pad=k + 6)
    blocked = solid
    ring = pr.ball(1)
    for _ in range(k):
        blocked = pr.spread(blocked, ring, True)
    outside = flood(~blocked)
    # a pocket is somewhere the outside cannot reach; inner corners and narrow slots are not pockets
    core = ~blocked & ~outside
    core = pr.spread(pr.spread(core, ring, False), ring, True) & core
    if not core.any():
        return None
    for _ in range(k):
        outside = pr.spread(outside, ring, True)
    gap = ~outside & ~solid
    for _ in range(2 * k + 2):
        core = pr.spread(core, ring, True) & gap
    # overlap the wall from the inside, never past it
    core |= solid & pr.spread(core, pr.ball(2), True)
    return mesh(core, origin, pitch)
