import json
import struct

import numpy as np
import pytest

from figment import fixes, printing

CUBE = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
FACES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def box(size, at=(0, 0, 0), inward=False):
    return CUBE * size + at, FACES[:, ::-1] if inward else FACES


def join(*parts):
    v, t, n = [], [], 0
    for a, b in parts:
        v.append(a)
        t.append(b + n)
        n += len(a)
    return np.concatenate(v), np.concatenate(t)


def glb(path, v, t):
    vb, tb = v.astype("<f4").tobytes(), t.astype("<u4").tobytes()
    j = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": len(vb) + len(tb)}],
         "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(vb)}, {"buffer": 0, "byteOffset": len(vb), "byteLength": len(tb)}],
         "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(v), "type": "VEC3"},
                       {"bufferView": 1, "componentType": 5125, "count": t.size, "type": "SCALAR"}],
         "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}]}
    js = json.dumps(j).encode()
    js += b" " * (-len(js) % 4)
    body = vb + tb
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(body)) + struct.pack("<II", len(js), 0x4E4F534A) + js
                     + struct.pack("<II", len(body), 0x004E4942) + body)
    return path


def stl_points(data):
    n = struct.unpack("<I", data[80:84])[0]
    assert len(data) == 84 + 50 * n
    rec = np.frombuffer(data[84:], np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return rec["v"], rec["n"]


def test_test_cube_faces_point_outwards():
    v, t = box(2)
    assert (np.cross(v[t[:, 0]], v[t[:, 1]]) * v[t[:, 2]]).sum() / 6 == pytest.approx(8)


def test_stl_is_to_scale_upright_and_outward(tmp_path):
    # 1 wide, 4 tall (glTF Y), 2 deep
    v, t = box((1, 4, 2), (5, 5, 5))
    data, rep, _ = printing.prepare(glb(tmp_path / "a.glb", v, t), 80, 0.8, False)
    tri, n = stl_points(data)
    assert rep["size_mm"] == [20, 40, 80]
    assert tri.min((0, 1)) == pytest.approx([-10, -20, 0], abs=1e-3)
    assert (np.cross(tri[:, 0], tri[:, 1]) * tri[:, 2]).sum() / 6 == pytest.approx(64000, rel=1e-3)
    assert rep["volume_cm3"] == pytest.approx(64, rel=0.03)
    assert np.linalg.norm(n, axis=1) == pytest.approx(1)


@pytest.mark.parametrize("width,flagged", [(0.4, True), (0.7, True), (1.0, False), (3.0, False)])
def test_a_rod_is_flagged_only_below_the_minimum(width, flagged):
    v, t = join(box((20, 20, 20)), box((width, width, 25), (10, 10, 18)))
    r = printing.thin_parts(v, t, 0.8)
    assert (r["areas"] > 0) is flagged
    if flagged:
        assert r["areas"] == 1 and np.concatenate(r["weak"])[:, 2].min() > 20


def test_thin_wall_is_flagged():
    v, t = join(box((20, 20, 10)), box((20, 0.5, 20), (0, 10, 9)))
    assert printing.thin_parts(v, t, 1.2)["areas"] == 1


def test_sharp_corners_of_a_solid_are_not_thin():
    assert printing.thin_parts(*box((15, 15, 15)), 0.8)["areas"] == 0


def test_hollow_shell_counts_as_thin_and_empty_inside():
    v, t = join(box(20), box(19, (0.5, 0.5, 0.5), inward=True))
    r = printing.thin_parts(v, t, 1.2)
    assert r["share"] > 0.9
    assert r["volume_cm3"] == pytest.approx((20**3 - 19**3) / 1000, rel=0.1)


def test_overlapping_solids_are_not_counted_twice():
    v, t = join(box(10), box(10, (0, 0, 5)))
    assert printing.thin_parts(v, t, 0.8)["volume_cm3"] == pytest.approx(1.5, rel=0.03)


def test_specks_go_and_real_parts_stay():
    v, t = join(box(10), box(0.1, (20, 0, 0)), box(3, (0, 20, 0)))
    kept, dropped, pieces = printing.drop_specks(v, t)
    assert (dropped, pieces, len(kept)) == (1, 2, 24)


def test_seams_are_welded_and_faults_counted():
    v, t = box(1)
    split_v, split_t = v[t.ravel()], np.arange(t.size).reshape(-1, 3)
    w, wt = printing.weld(split_v, split_t)
    assert len(w) == 8 and printing.edge_faults(wt) == (0, 0)
    assert printing.edge_faults(wt[1:]) == (3, 0)


def test_base_sits_flat_under_the_feet_and_overlaps(tmp_path):
    v, t = box((1, 4, 1))
    data, rep, _ = printing.prepare(glb(tmp_path / "a.glb", v, t), 80, 0.8, True)
    tri, _ = stl_points(data)
    assert tri[:, :, 2].min() == pytest.approx(0, abs=1e-4)
    assert rep["size_mm"][2] == pytest.approx(82.5) and rep["size_mm"][0] > 20
    disc = tri[12:]
    assert (np.cross(disc[:, 0], disc[:, 1]) * disc[:, 2]).sum() > 0
    figure = tri[:12]
    assert figure[:, :, 2].min() < printing.BASE_MM


def test_very_large_print_says_it_cannot_check_rather_than_passing():
    assert printing.thin_parts(*box((2000, 2000, 2000)), 0.8) is None


def volume(v, t):
    return (np.cross(v[t[:, 0]], v[t[:, 1]]) * v[t[:, 2]]).sum() / 6


def test_surface_is_closed_outward_and_the_right_size():
    g = np.zeros((60, 60, 60), bool)
    g[5:55, 8:50, 10:48] = True
    v, t = fixes.surface(g, np.zeros(3), 0.5)
    assert printing.edge_faults(t) == (0, 0)
    assert volume(v, t) == pytest.approx(50 * 42 * 38 * 0.125, rel=0.02)
    assert v.min(0) == pytest.approx(np.array([4.5, 7.5, 9.5]) * 0.5, abs=0.3)


def test_thickening_fixes_a_rod_and_leaves_the_rest_alone():
    v, t = join(box((20, 20, 20)), box((0.4, 0.4, 20), (10, 10, 19)))
    assert len(printing.thin_parts(v, t, 0.8)["weak"]) == 1
    ev, et = fixes.thicken(v, t, 0.8)
    assert ev[:, 2].min() > 17 and ev[:, :2].min() > 8 and ev[:, :2].max() < 13
    both = printing.join([(v, t), (ev, et)])
    assert printing.thin_parts(*both, 0.8)["areas"] == 0
    assert np.ptp(ev[:, 0]) < 2.2
    assert printing.edge_faults(et)[0] == 0


def test_nothing_is_added_to_a_sturdy_model():
    assert fixes.thicken(*box(20), 0.8) is None
    assert fixes.fill(*box(20), 3) is None


def test_fill_makes_a_sealed_shell_solid_without_poking_out():
    v, t = join(box(20), box(19, (0.5, 0.5, 0.5), inward=True))
    ev, et = fixes.fill(v, t, 0)
    assert ev.min() > -0.02 and ev.max() < 20.02
    whole = printing.thin_parts(*printing.join([(v, t), (ev, et)]), 0.8)
    assert whole["volume_cm3"] == pytest.approx(8, rel=0.04) and whole["areas"] == 0


def jar(mouth):
    """A 20 mm cube with a 14 mm cavity, open at the top through a square mouth."""
    w = (20 - mouth) / 2
    lid = [box((w, 20, 3), (0, 0, 17)), box((w, 20, 3), (20 - w, 0, 17)), box((20, w, 3), (0, 0, 17)), box((20, w, 3), (0, 20 - w, 17))]
    return join(box((20, 20, 3)), box((3, 20, 20)), box((3, 20, 20), (17, 0, 0)), box((20, 3, 20)), box((20, 3, 20), (0, 17, 0)), *lid)


def test_fill_closes_a_pocket_whose_mouth_is_small_enough():
    ev, et = fixes.fill(*jar(2), 4)
    assert ev[:, :2].min() > 1 and ev[:, :2].max() < 19
    assert volume(ev, et) > 14**3 * 0.95
    assert fixes.fill(*jar(6), 4) is None


def test_fill_leaves_inner_corners_and_slots_alone():
    corner = join(box((20, 20, 2)), box((2, 20, 20)), box((20, 2, 20)))
    slot = join(box((20, 9, 20)), box((20, 9, 20), (0, 11, 0)), box((20, 20, 2)))
    assert fixes.fill(*corner, 6) is None and fixes.fill(*slot, 4) is None


def test_tips_and_long_parts_are_told_apart():
    v, t = join(box(20), box((0.4, 0.4, 12), (3, 3, 19)), box((0.4, 0.4, 3.2), (15, 15, 19)))
    r = printing.thin_parts(v, t, 0.8)
    assert (len(r["weak"]), len(r["tips"])) == (1, 1)


def test_prepare_reports_what_it_fixed(tmp_path):
    v, t = join(box((20, 20, 20)), box((0.4, 20, 0.4), (10, 19, 10)))
    data, rep, pts = printing.prepare(glb(tmp_path / "a.glb", v, t), 39, 0.8, True, thicken=True)
    assert rep["weak_before"] == 1 and rep["weak"] == 0 and rep["thickened"] and not rep["filled"]
    assert sum(rep["parts"]) == rep["triangles"] == len(stl_points(data)[0]) and rep["parts"][1] > 0
    assert pts == {"weak": [], "tips": []}
