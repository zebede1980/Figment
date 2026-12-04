import asyncio
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from figment import colour, images, workflows
from figment.pipeline import Pipeline
from figment.store import Store
from test_core import FLOWS, tiny_glb


def png(img):
    b = io.BytesIO()
    img.save(b, "PNG")
    return b.getvalue()


def lit_picture(size=256):
    """Plain colour regions with fine stripes, lit from the left so the right is in shadow."""
    x = np.linspace(0, 1, size)[None, :, None]
    albedo = np.where(np.arange(size)[:, None, None] < size // 2, [0.8, 0.3, 0.2], [0.2, 0.5, 0.8]) * np.ones((size, size, 3))
    albedo = albedo * np.where((np.arange(size) // 3 % 2)[None, :, None] == 0, 1.0, 0.8)
    shading = 1.0 - 0.8 * x
    to8 = lambda a: Image.fromarray((colour.to_srgb(a) * 255 + 0.5).astype(np.uint8))
    return to8(albedo * shading), to8(albedo), albedo


def test_blur_keeps_a_flat_image_flat_and_the_same_size():
    x = np.full((50, 70), 3.0)
    assert colour.blur(x, 6).shape == (50, 70) and np.allclose(colour.blur(x, 6), 3.0)


def test_painted_shading_goes_and_fine_detail_stays():
    photo, render, albedo = lit_picture()
    out = colour.to_linear(np.asarray(colour.remove_lighting(photo, render, Image.new("L", photo.size, 255)), np.float32) / 255)
    before = colour.to_linear(np.asarray(photo, np.float32) / 255)
    left, right = out[10:118, 20:60].mean(), out[10:118, 196:236].mean()
    assert abs(left / right - 1) < 0.1 < abs(before[10:118, 20:60].mean() / before[10:118, 196:236].mean() - 1)
    stripes = out[60, 120:132, 0]
    assert stripes.max() / stripes.min() > 1.15


def test_strength_and_mask_limit_the_change():
    photo, render, _ = lit_picture()
    half = Image.new("L", photo.size, 0)
    half.paste(255, (0, 0, 128, 256))
    out = np.asarray(colour.remove_lighting(photo, render, half))
    assert np.array_equal(out[:, 140:], np.asarray(photo)[:, 140:])
    assert colour.remove_lighting(photo, render, half, 0) is photo
    a = colour.remove_lighting(photo, render, Image.new("L", photo.size, 255), 0.5)
    b = colour.remove_lighting(photo, render, Image.new("L", photo.size, 255), 1.0)
    p, a, b = (np.asarray(i, float)[:, 200:240].mean() for i in (photo, a, b))
    assert p < a < b


def test_transparency_survives_and_background_is_left_alone():
    photo, render, _ = lit_picture()
    photo = photo.convert("RGBA")
    photo.putalpha(Image.new("L", photo.size, 0).point(lambda _: 0))
    alpha = Image.new("L", photo.size, 0)
    alpha.paste(255, (32, 32, 224, 224))
    photo.putalpha(alpha)
    out = colour.remove_lighting(photo, render, Image.new("L", photo.size, 255))
    assert out.mode == "RGBA" and np.array_equal(np.asarray(out)[..., 3], np.asarray(alpha))
    assert np.array_equal(np.asarray(out)[:20], np.asarray(photo)[:20])


def test_base_png_is_the_glbs_texture():
    glb = tiny_glb(Image.new("RGB", (8, 8), (9, 99, 199)))
    assert Image.open(io.BytesIO(colour.base_png(glb))).getpixel((3, 3)) == (9, 99, 199)


def test_full_size_square_keeps_resolution_and_transparency():
    img = Image.new("RGBA", (1600, 2000), (0, 0, 0, 0))
    img.paste((200, 50, 50, 255), (300, 100, 1300, 1900))
    big, share = images.square(img, size=None, alpha=True)
    small, share2 = images.square(img)
    assert big.size == (1976, 1976) and big.mode == "RGBA" and small.size == (1024, 1024) and share == share2
    huge = Image.new("RGBA", (5000, 5000), (0, 0, 0, 0))
    huge.paste((1, 2, 3, 255), (100, 100, 4900, 4900))
    assert images.square(huge, size=None)[0].size == (3072, 3072)


def test_build_projects_only_when_given_a_picture():
    for wid in ("build_pixal3d", "build_pixal3d_mv"):
        g = workflows.fill(FLOWS[wid], front="f")
        assert "pb" not in g and "PH" not in g and "align_mask" in g
        assert "pb" in workflows.fill(FLOWS[wid], front="f", photo="p")


def test_projection_can_render_the_models_own_texture():
    g = workflows.fill(FLOWS["project_photo"], model="m", native="n")
    assert g["pr"]["inputs"]["texture"] == ["NT", 0] and "pb" not in g
    g = workflows.fill(FLOWS["project_photo"], model="m", photo="p")
    assert "texture" not in g["pr"]["inputs"] and "NT" not in g and "pb" in g


class Job:
    cancelled, message = False, ""

    def __init__(self):
        self.assets = []


class FakeComfy:
    """Answers each workflow with plausible pictures and a tiny model, and records what it was sent."""

    def __init__(self):
        self.graphs, self.uploads = [], {}

    async def upload(self, data, ext=".png"):
        name = f"up{len(self.uploads)}{ext}"
        self.uploads[name] = data
        return name

    async def run(self, graph, job, label):
        self.graphs.append(graph)
        subject = Image.new("RGB", (1024, 1024))
        subject.paste((180, 120, 60), (279, 46, 744, 977))
        mask = Image.new("RGB", (1024, 1024))
        mask.paste((255, 255, 255), (279, 46, 744, 977))
        if "cv" in graph or "file" in graph:
            out = {"align": [png(subject)], "align_mask": [png(mask)]}
            if "glb" in graph:
                out["glb"] = [tiny_glb(Image.new("RGB", (64, 64), (180, 120, 60)))]
            if "pb" in graph:
                out |= {"projected": [png(Image.new("RGB", (64, 64), (90, 60, 30)))], "confidence": [png(Image.new("L", (64, 64), 255))]}
            return out
        if "up" in graph:
            return {"out": [png(Image.new("RGB", (3072, 3072), (90, 60, 30)))]}
        return {"out": ["30.0"]}


@pytest.fixture
def pipe(tmp_path):
    store = Store(tmp_path)
    pid = store.create("t")["id"]
    pic = Image.new("RGBA", (800, 1000), (0, 0, 0, 0))
    pic.paste((200, 130, 70, 255), (200, 100, 600, 900))
    src = store.add(pid, "image", png(pic), ".png", "upload")
    return Pipeline(FakeComfy(), store, FLOWS), pid, src["id"]


def test_build_then_sharpen_removes_lighting_and_keeps_the_models_own_texture(pipe):
    p, pid, src = pipe
    job = Job()
    asyncio.run(p.build(job, pid, {"source": src, "seed": 1}))
    model = p.store.asset(pid, job.assets[0])
    assert model["info"]["lighting_removed"] == 1 and model["info"]["colours_matched"]
    assert p.store.side_file(pid, model["id"], "native.png").exists()
    build, project = p.comfy.graphs[-2:]
    assert "pb" not in build and "pb" in project and "NT" not in project
    assert Image.open(io.BytesIO(p.comfy.uploads[project["PH"]["inputs"]["image"]])).size == (1024, 1024)

    job = Job()
    asyncio.run(p.upscale(job, pid, {"source": model["id"], "sharpen": True}))
    up = p.store.asset(pid, job.assets[0])
    line_up, project = p.comfy.graphs[-2:]
    assert "NT" in line_up and "pb" not in line_up and "pb" in project
    assert up["info"]["lighting_removed"] == 1 and p.store.side_file(pid, up["id"], "native.png").exists()


def test_old_models_are_sharpened_without_lighting_removal(pipe):
    p, pid, src = pipe
    job = Job()
    asyncio.run(p.build(job, pid, {"source": src, "seed": 1, "delight": 0}))
    model = p.store.asset(pid, job.assets[0])
    assert model["info"]["lighting_removed"] == 0
    p.store.side_file(pid, model["id"], "native.png").unlink()
    job = Job()
    asyncio.run(p.upscale(job, pid, {"source": model["id"], "sharpen": True}))
    assert p.store.asset(pid, job.assets[0])["info"]["lighting_removed"] == 0
    assert "NT" not in p.comfy.graphs[-2]


@pytest.mark.parametrize("level,flow", [("gentle", "detail_moss"), ("strong", "detail_moss"), ("reimagine", "edit_qwen")])
def test_add_detail_uses_the_generating_prompt(pipe, level, flow):
    p, pid, src = pipe
    gen = p.store.add(pid, "image", png(Image.new("RGB", (1024, 1344), (5, 5, 5))), ".png", "generate", prompt="a brass owl")
    edit = p.store.add(pid, "image", png(Image.new("RGB", (1024, 1344), (5, 5, 5))), ".png", "edit", gen["id"], prompt="make it blue")
    p.comfy.run = lambda graph, job, label: _picture(p.comfy, graph)
    job = Job()
    asyncio.run(p.detail(job, pid, {"source": edit["id"], "level": level, "prompt": "the feathers"}))
    g = p.comfy.graphs[-1]
    assert ("ks" in g and "big" in g) == (flow == "detail_moss")
    if flow == "detail_moss":
        assert g["big"]["inputs"]["width"] == 1536 and g["big"]["inputs"]["height"] == 2016
        assert g["pos"]["inputs"]["text"].startswith("a brass owl") and "feathers" in g["pos"]["inputs"]["text"]
        assert g["ks"]["inputs"]["denoise"] == {"gentle": 0.3, "strong": 0.45}[level]
    a = p.store.asset(pid, job.assets[0])
    assert a["op"] == "detail" and a["parent"] == edit["id"] and a["info"]["level"] == level


async def _picture(comfy, graph):
    comfy.graphs.append(graph)
    return {"out": [png(Image.new("RGB", (1536, 2016), (5, 5, 5)))]}
