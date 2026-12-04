"""The operations the UI offers. Each takes a job, does its ComfyUI work and adds assets to the project."""
import asyncio
import json
import math
import random
import tempfile
from pathlib import Path

from PIL import Image

from . import colour, images, printing, workflows
from .comfy import Comfy, ComfyError
from .store import Store

TRANSPARENT = " Transparent background, output as an RGBA PNG cut-out."
PLAIN = " Plain flat light-grey background, no cast shadow."
FULL_BODY = (" Entire figure visible head to toe with margin, standing in a relaxed A-pose, arms slightly away from the body, "
             "facing the camera, even soft lighting.")
COMPLETE = ("Redraw this exact character or object complete and unobstructed, including any hidden or cropped parts in the same "
            "design. Keep the same face, colours, materials and outfit." + FULL_BODY + TRANSPARENT)
VIEW_TEXT = {
    "left": "left side view, strict 90 degree profile, facing left of frame",
    "back": "back view, seen directly from behind",
    "right": "right side view, strict 90 degree profile, facing right of frame",
}
MV_FOV = 20.0
MIN_IOU = 0.85
BLACK = (0, 0, 0, 255)
# MOSS repaints the enlarged picture this much: enough for new fine detail, little enough to keep the design.
DETAIL_STRENGTH = {"gentle": 0.3, "strong": 0.45}
DETAIL_WORDS = "Highly detailed, intricate fine textures, crisp detailed face."
REIMAGINE = ("Refine this exact image with much finer detail: crisp, expressive facial features and eyes, visible fabric weave, "
             "stitching and seams, leather grain, fur strands, wood grain and metal wear. Keep exactly the same design, colours, "
             "pose, proportions, framing and background.")


def pick_seed(p) -> int:
    return p["seed"] if p.get("seed") is not None else random.randrange(2**31 - 8)


class Pipeline:
    def __init__(self, comfy: Comfy, store: Store, flows: dict):
        self.comfy, self.store, self.flows = comfy, store, flows

    async def run(self, job):
        ops = {"generate": self.generate, "edit": self.edit, "inpaint": self.inpaint, "cutout": self.cutout,
               "complete": self.complete, "views": self.views, "build": self.build, "print": self.print, "upscale": self.upscale,
               "detail": self.detail}
        await ops[job.op](job, job.project, job.params)

    def flow(self, wid: str, stage: str | None = None) -> dict:
        f = self.flows.get(wid)
        if not f or (stage and f["stage"] != stage):
            raise ComfyError(f"Unknown workflow {wid!r}.")
        return f

    async def image_op(self, job, wid, label, **params) -> Image.Image:
        out = await self.comfy.run(workflows.fill(self.flow(wid), **params), job, label)
        if not out.get("out"):
            raise ComfyError(f"{label} returned no picture.")
        return images.from_bytes(out["out"][0])

    def load(self, pid, aid) -> Image.Image:
        if self.store.asset(pid, aid)["kind"] != "image":
            raise ComfyError("Pick a picture first, not a 3D model.")
        return Image.open(self.store.path(pid, aid))

    async def upload(self, img: Image.Image) -> str:
        return await self.comfy.upload(await asyncio.to_thread(images.png, img))

    def keep(self, job, pid, img, op, parent=None, **info) -> dict:
        a = self.store.add(pid, "image", images.png(img), ".png", op, parent, cutout=images.has_cutout(img),
                           width=img.width, height=img.height, **info)
        job.assets.append(a["id"])
        return a

    async def auto_cut(self, job, img: Image.Image) -> Image.Image:
        if images.has_cutout(img):
            return img
        flat = images.flatten(img)
        mask = await self.image_op(job, "cutout_auto", "Removing background", source=await self.upload(flat))
        return images.apply_mask(flat, mask)

    async def generate(self, job, pid, p):
        f = self.flow(p.get("workflow", "generate_qwen"), "generate")
        prompt, count = p["prompt"].strip(), p.get("count", 1)
        bg = p.get("background", "transparent")
        text = prompt + (FULL_BODY if p.get("full_body", True) else "")
        if bg == "transparent":
            text += TRANSPARENT if "qwen" in f["id"] else PLAIN
        elif bg == "plain":
            text += PLAIN
        first = pick_seed(p)
        for i in range(count):
            img = images.tidy(await self.image_op(job, f["id"], f"Drawing {i + 1}/{count}", prompt=text, seed=first + i,
                                                  width=p.get("width", 1024), height=p.get("height", 1344)))
            if bg == "transparent":
                img = await self.auto_cut(job, img)
            self.keep(job, pid, img, "generate", prompt=prompt, seed=first + i, workflow=f["id"])

    async def edit(self, job, pid, p):
        src = self.load(pid, p["source"])
        cut = images.has_cutout(src)
        seed = pick_seed(p)
        prompt = p["prompt"].strip() + " Keep everything else exactly unchanged." + (TRANSPARENT if cut else "")
        img = images.tidy(await self.image_op(job, "edit_qwen", "Editing", prompt=prompt, seed=seed,
                                              source=await self.upload(images.flatten(src))))
        if cut:
            img = await self.auto_cut(job, img)
        self.keep(job, pid, img, "edit", p["source"], prompt=p["prompt"], seed=seed)

    async def inpaint(self, job, pid, p):
        src = self.load(pid, p["source"])
        flat = images.flatten(src)
        mask = images.from_bytes(p["mask"]).convert("L").resize(flat.size)
        if not mask.getbbox():
            raise ComfyError("Paint over the part you want changed first.")
        # Zoom in on the painted area: AnyPaint ignores prompts for small patches of a large picture.
        box = images.focus_box(mask)
        part, part_mask = flat.crop(box), mask.crop(box)
        work = (1024, 1024) if part.width == part.height else (part.width // 16 * 16, part.height // 16 * 16)
        # AnyPaint reads the repaint area from transparency, so painted = transparent.
        holed = part.resize(work, Image.LANCZOS).convert("RGBA")
        holed.putalpha(part_mask.resize(work).point(lambda v: 0 if v > 127 else 255))
        seed = pick_seed(p)
        out = await self.image_op(job, "inpaint_moss", "Inpainting", prompt=p["prompt"].strip(), seed=seed,
                                  source=await self.upload(holed))
        edited = flat.copy()
        edited.paste(out.convert("RGB").resize(part.size, Image.LANCZOS), box[:2])
        if images.has_cutout(src):
            edited = await self.auto_cut(job, edited)
        else:
            src = flat
        img = images.keep_outside(src, edited, mask)
        self.keep(job, pid, img, "inpaint", p["source"], prompt=p["prompt"], seed=seed)

    async def cutout(self, job, pid, p):
        src = images.flatten(self.load(pid, p["source"]))
        name = await self.upload(src)
        if p.get("text") or p.get("points"):
            pos = [{"x": q["x"], "y": q["y"]} for q in p.get("points") or [] if q.get("keep", True)]
            neg = [{"x": q["x"], "y": q["y"]} for q in p.get("points") or [] if not q.get("keep", True)]
            mask = await self.image_op(job, "cutout_sam", "Finding the subject", source=name, text=p.get("text") or None,
                                       positive=json.dumps(pos) if pos else None, negative=json.dumps(neg) if neg else None)
        else:
            mask = await self.image_op(job, "cutout_auto", "Removing background", source=name)
        cut = images.apply_mask(src, mask)
        if not images.bbox(cut):
            raise ComfyError("Nothing matched. Try other words, or click on the subject.")
        self.keep(job, pid, images.crop_to_subject(cut), "cutout", p["source"], text=p.get("text"))

    async def complete(self, job, pid, p):
        src = images.flatten(self.load(pid, p["source"]))
        s = 1024 / max(src.size)
        src = src.resize((max(32, round(src.width * s)), max(32, round(src.height * s))), Image.LANCZOS)
        seed, extra = pick_seed(p), p.get("prompt", "").strip()
        img = images.tidy(await self.image_op(job, "reframe_qwen", "Redrawing complete figure", seed=seed,
                                              prompt=f"{COMPLETE} {extra}".strip(), source=await self.upload(src)))
        self.keep(job, pid, await self.auto_cut(job, img), "complete", p["source"], prompt=extra, seed=seed)

    def description(self, pid, aid) -> str:
        """The prompt the picture was generated from, if any. Edit prompts are instructions, not descriptions."""
        while aid:
            a = self.store.asset(pid, aid)
            if a["op"] == "generate":
                return a["info"].get("prompt", "")
            aid = a["parent"]
        return ""

    async def detail(self, job, pid, p):
        src = self.load(pid, p["source"])
        flat, level, focus, seed = images.flatten(src), p.get("level", "gentle"), p.get("prompt", "").strip(), pick_seed(p)
        if level == "reimagine":
            text = REIMAGINE + (f" Put the most detail into {focus}." if focus else "")
            img = await self.image_op(job, "edit_qwen", "Adding detail", prompt=text, seed=seed, source=await self.upload(flat))
        else:
            # 1.5 times larger, but no more than MOSS handles well; a picture already that big is only refined
            s = max(1.0, min(1.5, 2048 / max(flat.size), (3.2e6 / (flat.width * flat.height)) ** 0.5))
            w, h = round(flat.width * s / 16) * 16, round(flat.height * s / 16) * 16
            text = " ".join(filter(None, [self.description(pid, p["source"]), DETAIL_WORDS, f"Especially detailed {focus}." if focus else ""]))
            img = await self.image_op(job, "detail_moss", "Adding detail", prompt=text, seed=seed, width=w, height=h,
                                      denoise=DETAIL_STRENGTH[level], source=await self.upload(flat))
        img = images.tidy(img)
        if images.has_cutout(src):
            img = await self.auto_cut(job, img)
        self.keep(job, pid, img, "detail", p["source"], level=level, prompt=focus, seed=seed)

    async def views(self, job, pid, p):
        name = await self.upload(images.flatten(self.load(pid, p["source"])))
        seed, hint = pick_seed(p), p.get("prompt", "").strip()
        for v in p.get("views") or list(VIEW_TEXT):
            text = (f"Show the same character or object from a different camera angle: {VIEW_TEXT[v]}. Same pose, same outfit and "
                    f"accessories on the same side of the body, same scale and eye-level framing, whole subject visible.{PLAIN} {hint}")
            img = images.tidy(await self.image_op(job, "edit_qwen", f"Drawing {v} view", prompt=text, seed=seed, source=name))
            self.keep(job, pid, await self.auto_cut(job, img), "view", p["source"], view=v, seed=seed)

    async def build(self, job, pid, p):
        views = {v: p[v] for v in VIEW_TEXT if p.get(v)}
        shot = await self.stage(job, pid, p["source"], views)
        count, first = p.get("count", 1), pick_seed(p)
        opts = {"resolution": p.get("resolution", 1024), "faces": p.get("faces", 200000), "texture": p.get("texture", 2048)}
        for i in range(count):
            seed = first + i
            tseed = p["texture_seed"] if p.get("texture_seed") is not None else seed + 1
            await self.make(job, pid, shot, seed, tseed, opts, p.get("match_colours", True), f"Building model {i + 1}/{count}",
                            delight=p.get("delight", 1.0))

    async def stage(self, job, pid, source, views) -> dict:
        """Everything the 3D model needs from the pictures: squared crops, uploads and the camera they imply.

        Pixal3D takes a 1024 square; the picture projected onto the texture keeps its own resolution and transparency."""
        cut = await self.auto_cut(job, self.load(pid, source))
        front, share = images.square(cut)
        photo, _ = images.square(cut, size=None, alpha=True)
        given = {}
        for v, aid in views.items():
            sq, _ = images.square(await self.auto_cut(job, self.load(pid, aid)), height_share=share)
            given[v] = await self.upload(sq)
        name = await self.upload(front)
        if given:
            fov, dist = MV_FOV, 1.1 * 0.5 / math.tan(math.radians(MV_FOV) / 2)
        else:
            out = await self.comfy.run(workflows.fill(self.flow("fov"), source=name), job, "Estimating camera")
            fov = float(out["out"][0])
            dist = 0.5 / math.tan(math.radians(fov) / 2)
        return {"source": source, "views": views, "front": front, "name": name, "photo": photo, "given": given, "fov": fov, "distance": dist}

    async def make(self, job, pid, shot, seed, tseed, opts, match, label, op="build", sharp=False, delight=1.0):
        out = await self.comfy.run(
            workflows.fill(self.flow("build_pixal3d_mv" if shot["given"] else "build_pixal3d"), front=shot["name"],
                           fov=shot["fov"], distance=shot["distance"], seed=seed, texture_seed=tseed, **opts, **shot["given"]), job, label)
        glb = next((b for b in out.get("glb", []) if isinstance(b, bytes) and b[:4] == b"glTF"), None)
        if glb is None:
            raise ComfyError("ComfyUI finished but returned no GLB file.")
        native = colour.base_png(glb)
        render, rmask = images.from_bytes(out["align"][0]), images.from_bytes(out["align_mask"][0])
        iou = images.silhouette_iou(render, shot["front"])
        matched, lit = False, 0.0
        if match and iou >= MIN_IOU:
            glb, matched, lit = await self.project(job, glb, shot, render, rmask, delight, opts["texture"])
        a = self.store.add(pid, "model", glb, ".glb", op, shot["source"], seed=seed, texture_seed=tseed, views=sorted(shot["views"]),
                           view_ids=shot["views"], iou=round(iou, 3), colours_matched=matched, sharpened=sharp and matched,
                           lighting_removed=lit, **opts)
        self.store.side_file(pid, a["id"], "native.png").write_bytes(native)
        job.assets.append(a["id"])

    async def project(self, job, glb, shot, render, rmask, delight, texture, model=None, base=None):
        """Put the picture on the model, after taking its painted lighting out. Returns (glb, matched, lighting removed)."""
        photo, lit = shot["photo"], 0.0
        if delight:
            job.message = "Removing painted lighting"
            photo = await asyncio.to_thread(colour.remove_lighting, photo, render, rmask, delight)
            lit = delight if photo is not shot["photo"] else 0.0
        out = await self.comfy.run(workflows.fill(
            self.flow("project_photo"), model=model or await self.comfy.upload(glb, ".glb"), photo=await self.upload(images.flatten(photo, BLACK)),
            fov=shot["fov"], distance=shot["distance"], texture=texture), job, "Projecting the picture")
        job.message = "Matching colours to the picture"
        glb, matched = await asyncio.to_thread(match_colours, glb, out["projected"][0], out["confidence"][0], base)
        return glb, matched, lit if matched else 0.0

    def views_of(self, pid, model) -> dict:
        """The view pictures a model was built from. Older models only recorded which sides, not which pictures."""
        known = model["info"].get("view_ids")
        if known is not None:
            return known
        found = {}
        for a in self.store.get(pid)["assets"]:
            if a["op"] == "view" and a["parent"] == model["parent"] and a["created"] < model["created"]:
                found[a["info"]["view"]] = a["id"]
        missing = [v for v in model["info"].get("views", []) if v not in found]
        if missing:
            raise ComfyError(f"Cannot tell which pictures this model's {', '.join(missing)} view came from. Build it again first.")
        return {v: found[v] for v in model["info"].get("views", [])}

    async def sharpen(self, job, name) -> Image.Image:
        try:
            return await self.image_op(job, "sharpen_seedvr2", "Sharpening the picture", source=name)
        except ComfyError as e:
            if "memory" not in str(e).lower():
                raise
        return await self.image_op(job, "sharpen_seedvr2", "Sharpening the picture (low memory)", source=name, resolution=2048, swap=24)

    async def upscale(self, job, pid, p):
        model = self.store.asset(pid, p["source"])
        info, rebuild = model["info"], p.get("rebuild")
        if not rebuild and not p.get("sharpen"):
            raise ComfyError("Tick at least one kind of upscale.")
        shot = await self.stage(job, pid, model["parent"], self.views_of(pid, model))
        delight = p.get("delight", 1.0)
        if p.get("sharpen"):
            sharp = (await self.sharpen(job, await self.upload(images.flatten(shot["photo"], BLACK)))).convert("RGBA")
            sharp.putalpha(shot["photo"].getchannel("A").resize(sharp.size, Image.LANCZOS))
            shot["photo"] = sharp
        if rebuild:
            opts = {"resolution": rebuild, "faces": p.get("faces", 700000), "texture": 4096}
            return await self.make(job, pid, shot, info["seed"], info["texture_seed"], opts, True, f"Rebuilding at {rebuild}", "upscale",
                                   bool(p.get("sharpen")), delight)
        glb = self.store.path(pid, model["id"]).read_bytes()
        # Models from before December 2026 have no copy of their own texture, so their painted lighting stays.
        native = self.store.side_file(pid, model["id"], "native.png")
        native = native.read_bytes() if native.exists() else None
        name = await self.comfy.upload(glb, ".glb")
        out = await self.comfy.run(workflows.fill(self.flow("project_photo"), model=name, native=native and await self.comfy.upload(native),
                                                  fov=shot["fov"], distance=shot["distance"]), job, "Lining the model up with its picture")
        render, rmask = images.from_bytes(out["align"][0]), images.from_bytes(out["align_mask"][0])
        iou = images.silhouette_iou(render, shot["front"])
        if iou < MIN_IOU:
            raise ComfyError(f"The model's outline only matches its picture {iou:.0%}, so sharpening would smear. Rebuild it instead.")
        glb, done, lit = await self.project(job, glb, shot, render, rmask, delight if native else 0.0, 4096, name,
                                            native and images.from_bytes(native).convert("RGB"))
        if not done:
            raise ComfyError("The picture did not cover enough of the model to sharpen it.")
        a = self.store.add(pid, "model", glb, ".glb", "upscale", model["parent"], **{
            **info, "iou": round(iou, 3), "colours_matched": True, "sharpened": True, "texture": 4096, "view_ids": shot["views"], "lighting_removed": lit})
        if native:
            self.store.side_file(pid, a["id"], "native.png").write_bytes(native)
        job.assets.append(a["id"])

    async def print(self, job, pid, p):
        if self.store.asset(pid, p["source"])["kind"] != "model":
            raise ComfyError("Pick a 3D model first.")
        job.message = "Checking the model and writing the STL"
        data, report, points = await asyncio.to_thread(
            printing.prepare, self.store.path(pid, p["source"]), p.get("height_mm", 100.0), p.get("min_mm", 0.8), p.get("base", True),
            p.get("thicken", False), p.get("fill", False), p.get("bridge_mm", 10.0))
        a = self.store.add(pid, "print", data, ".stl", "print", p["source"], **report)
        self.store.put_extra(pid, a["id"], points)
        job.assets.append(a["id"])


def match_colours(glb: bytes, projected: bytes, confidence: bytes, base: Image.Image | None = None) -> tuple[bytes, bool]:
    """base: the texture unseen parts start from; the GLB's own when None."""
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d) / "in.glb", Path(d) / "out.glb"
        src.write_bytes(glb)
        photo, base = images.from_bytes(projected).convert("RGB"), base or colour.get_base(src)
        if photo.width > base.width:
            base = base.resize(photo.size, Image.LANCZOS)
        img, seen = colour.transfer(base, photo, images.from_bytes(confidence))
        if not seen:
            return glb, False
        colour.replace_base(src, img, dst)
        return dst.read_bytes(), True
