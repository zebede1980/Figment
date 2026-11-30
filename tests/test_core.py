import io
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from figment import colour, images, server, workflows
from figment.store import NotFound, Store

FLOWS = workflows.load_all(Path(__file__).parent.parent / "workflows")


@pytest.mark.parametrize("wid", sorted(FLOWS))
def test_filled_graph_has_no_dangling_links_or_placeholders(wid):
    w = FLOWS[wid]
    g = workflows.fill(w)
    for node in g.values():
        for v in node["inputs"].values():
            assert not (isinstance(v, str) and v.startswith("$")), v
            if isinstance(v, list) and len(v) == 2 and isinstance(v[0], str):
                assert v[0] in g


def test_optional_nodes_drop_out():
    w = FLOWS["build_pixal3d_mv"]
    g = workflows.fill(w, front="f", back="b")
    assert "backL" in g and "leftL" not in g
    assert "left" not in g["cond"]["inputs"] and g["cond"]["inputs"]["back"] == ["backL", 0]


def test_prompt_text_starting_with_a_dollar_is_safe():
    g = workflows.fill(FLOWS["edit_qwen"], prompt="$seed", source="x")
    assert g["text"]["inputs"]["prompt"] == "$seed"


def test_unknown_parameter_is_refused():
    with pytest.raises(KeyError):
        workflows.fill(FLOWS["fov"], nonsense=1)


def test_problems_reports_missing_node_and_model():
    info = {c: {"input": {}} for n in FLOWS["cutout_auto"]["graph"].values() for c in [n["class_type"]]}
    info["LoadBackgroundRemovalModel"] = {"input": {"required": {"bg_removal_name": ["COMBO", {"options": ["other.safetensors"]}]}}}
    del info["RemoveBackground"]
    assert workflows.problems(FLOWS["cutout_auto"], info) == ["model birefnet.safetensors", "node RemoveBackground"]


def figure(w, h, size=(400, 400)):
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    x, y = (size[0] - w) // 2, (size[1] - h) // 2
    ImageDraw.Draw(img).rectangle((x, y, x + w - 1, y + h - 1), fill=(200, 60, 40, 255))
    return img


def test_square_matches_height_across_views():
    front, share = images.square(figure(200, 300))
    side, _ = images.square(figure(60, 150), height_share=share)
    tall = [np.flatnonzero((np.asarray(i.convert("L")) > 6).any(1)) for i in (front, side)]
    assert abs((tall[0][-1] - tall[0][0]) - (tall[1][-1] - tall[1][0])) <= 12
    assert front.size == side.size == (1024, 1024)


def test_square_rejects_an_empty_cutout():
    with pytest.raises(ValueError):
        images.square(Image.new("RGBA", (50, 50), (0, 0, 0, 0)))


def test_nearly_opaque_alpha_is_not_a_cutout():
    img = Image.new("RGBA", (50, 50), (9, 9, 9, 251))
    assert not images.has_cutout(img) and images.tidy(img).mode == "RGB"
    assert images.tidy(figure(100, 100)).mode == "RGBA"


def test_keep_outside_restores_unpainted_pixels():
    a, b = Image.new("RGB", (200, 200), (10, 20, 30)), Image.new("RGB", (200, 200), (250, 250, 250))
    m = Image.new("L", (200, 200), 0)
    ImageDraw.Draw(m).rectangle((80, 80, 120, 120), fill=255)
    out = images.keep_outside(a, b, m)
    assert out.getpixel((10, 10)) == (10, 20, 30) and out.getpixel((100, 100)) == (250, 250, 250)


def test_inpainting_a_cutout_keeps_its_original_edge():
    src, m = figure(100, 100, (200, 200)), Image.new("L", (200, 200), 0)
    ImageDraw.Draw(m).rectangle((90, 90, 110, 110), fill=255)
    out = images.keep_outside(src, Image.new("RGBA", (200, 200), (0, 0, 255, 255)), m)
    assert out.getpixel((10, 10))[3] == 0 and out.getpixel((60, 60)) == src.getpixel((60, 60))
    assert out.getpixel((100, 100)) == (0, 0, 255, 255)


@pytest.mark.parametrize("rect", [(0, 0, 20, 20), (980, 1300, 1023, 1343), (300, 300, 500, 350), (5, 5, 1000, 1300)])
def test_focus_box_contains_the_mask_and_stays_inside(rect):
    m = Image.new("L", (1024, 1344), 0)
    ImageDraw.Draw(m).rectangle(rect, fill=255)
    x0, y0, x1, y1 = images.focus_box(m)
    b = m.getbbox()
    assert 0 <= x0 <= b[0] and 0 <= y0 <= b[1] and b[2] <= x1 <= 1024 and b[3] <= y1 <= 1344


def tiny_glb(img):
    b = io.BytesIO()
    img.save(b, "PNG")
    chunks = [b"\1\2\3\4\5\6\7\0", b.getvalue()]
    views, blob = [], b""
    for c in chunks:
        blob += b"\0" * (-len(blob) % 4)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(c)})
        blob += c
    blob += b"\0" * (-len(blob) % 4)
    j = {"asset": {"version": "2.0"}, "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "images": [{"bufferView": 1}],
         "textures": [{"source": 0}], "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]}
    js = json.dumps(j).encode()
    js += b" " * (-len(js) % 4)
    return struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(blob)) + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(blob), 0x004E4942) + blob


def test_glb_texture_swap_keeps_other_data(tmp_path):
    src, dst = tmp_path / "a.glb", tmp_path / "b.glb"
    src.write_bytes(tiny_glb(Image.new("RGB", (8, 8), (1, 2, 3))))
    colour.replace_base(src, Image.new("RGB", (64, 64), (200, 100, 50)), dst)
    assert colour.get_base(dst).getpixel((5, 5)) == (200, 100, 50)
    j, b = colour.read_glb(dst)
    v = j["bufferViews"][0]
    assert b[v["byteOffset"]:v["byteOffset"] + 8] == b"\1\2\3\4\5\6\7\0"
    assert struct.unpack("<I", dst.read_bytes()[8:12])[0] == dst.stat().st_size


def test_colour_shift_reaches_unseen_texels():
    rng = np.random.default_rng(1)
    o = np.full((128, 128, 3), (20, 40, 90), np.uint8)
    o[:, 64:] = (110, 30, 40)
    o = np.clip(o + rng.integers(-4, 5, o.shape), 0, 255).astype(np.uint8)
    p = o.copy()
    p[:, :64] = (20, 90, 90)
    p[:, 64:] = (150, 60, 20)
    c = np.zeros((128, 128), np.uint8)
    c[:64] = 255
    out, seen = colour.transfer(*(Image.fromarray(x) for x in (o, p, c)), k=4)
    out = np.asarray(out, float)
    assert 0.4 < seen < 0.6
    assert np.abs(out[100, 10] - (20, 90, 90)).max() < 14 and np.abs(out[100, 120] - (150, 60, 20)).max() < 14


def test_store_rejects_path_tricks(tmp_path):
    s = Store(tmp_path)
    for bad in ("..", "../../etc", "a" * 12 + "\n", "zz"):
        with pytest.raises(NotFound):
            s.get(bad)


def test_cross_origin_and_bad_host_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(server.account, "file", tmp_path / "auth.json")
    server.account.set_login("sam", "test-password-1")
    with TestClient(server.app, base_url="http://127.0.0.1:8765") as c:
        assert c.post("/login", data={"username": "sam", "password": "test-password-1"}, follow_redirects=False).status_code == 303
        assert c.post("/api/projects", json={"name": "x"}, headers={"origin": "https://evil.example"}).status_code == 403
        assert c.get("/api/projects", headers={"host": "evil.example"}).status_code == 400
        assert c.get("/api/projects/ffffffffffff").status_code == 404
        assert c.post("/api/projects", json={"name": ""}, headers={"origin": "https://127.0.0.1:8765"}).status_code == 200
        for bad in ("null", "https://127.0.0.1", "https://127.0.0.1:8765.evil.example", "https://evil.example/127.0.0.1:8765"):
            assert c.post("/api/projects", json={"name": "x"}, headers={"origin": bad}).status_code == 403
