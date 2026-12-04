import asyncio
import base64
import binascii
import os
import secrets
import time
import traceback
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from . import auth, images, workflows
from .comfy import Cancelled, Comfy, ComfyError
from .pipeline import Pipeline
from .store import NotFound, Store

ROOT = Path(__file__).resolve().parent.parent
PORT = int(os.environ.get("FIGMENT_PORT", "8765"))
# names this app answers to besides localhost, for use behind a reverse proxy
HOSTS = [h.strip() for h in os.environ.get("FIGMENT_HOSTS", "").split(",") if h.strip()]
MAX_UPLOAD = 40 * 1024 * 1024
MEDIA = {".png": "image/png", ".glb": "model/gltf-binary", ".stl": "model/stl"}

store = Store(Path(os.environ.get("FIGMENT_DATA", ROOT / "data")))
flows = workflows.load_all(ROOT / "workflows")
comfy = Comfy(os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188"))
pipeline = Pipeline(comfy, store, flows)
account = auth.Account(store.root / "auth.json")


class Job:
    def __init__(self, project, op, params):
        self.id, self.project, self.op, self.params = secrets.token_hex(6), project, op, params
        self.state, self.message, self.assets, self.cancelled = "queued", "Queued", [], False
        self.started, self.finished = None, None

    def view(self):
        end = self.finished or time.time()
        return {"id": self.id, "project": self.project, "op": self.op, "state": self.state, "message": self.message,
                "assets": self.assets, "seconds": round(end - self.started, 1) if self.started else 0}


jobs: dict[str, Job] = {}
queue: asyncio.Queue = asyncio.Queue()


async def worker():
    while True:
        job = await queue.get()
        if job.cancelled:
            job.state, job.message = "cancelled", "Cancelled"
            continue
        job.state, job.started = "running", time.time()
        try:
            await pipeline.run(job)
            job.state, job.message = "done", "Done"
        except Cancelled:
            job.state, job.message = "cancelled", "Cancelled"
        except (ComfyError, NotFound, ValueError) as e:
            job.state, job.message = "error", str(e)
        except httpx.HTTPError as e:
            job.state, job.message = "error", f"ComfyUI connection problem: {type(e).__name__}"
        except Exception as e:  # one bad job must not kill the worker
            job.state, job.message = "error", f"{type(e).__name__}: {e}"
            traceback.print_exc()
        finally:
            job.finished, job.params = time.time(), {}


@asynccontextmanager
async def lifespan(_):
    task = asyncio.create_task(worker())
    yield
    task.cancel()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", *HOSTS])

limiter = auth.install(app, account, os.environ.get("FIGMENT_TRUST_PROXY", "").lower() == "true")


@app.middleware("http")
async def same_origin(request: Request, call_next):
    # A web page you visit must not be able to drive this app through your browser. The scheme is not compared,
    # because a proxy that handles HTTPS passes requests on as plain HTTP.
    origin = request.headers.get("origin")
    if request.method != "GET" and origin and urlsplit(origin).netloc != request.headers.get("host"):
        return JSONResponse({"detail": "Cross-origin request refused."}, 403)
    response = await call_next(request)
    if not request.url.path.startswith("/vendor"):
        response.headers.setdefault("Cache-Control", "no-cache")
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "same-origin"
    return response


@app.exception_handler(NotFound)
async def not_found(_, e):
    return JSONResponse({"detail": str(e)}, 404)


@app.get("/api/status")
async def status():
    try:
        info, q = await asyncio.gather(comfy.get("/object_info"), comfy.get("/queue"))
    except (ComfyError, httpx.HTTPError) as e:
        return {"comfy": False, "message": str(e), "workflows": []}
    return {"comfy": True, "queue": len(q["queue_running"]) + len(q["queue_pending"]), "workflows": [
        {"id": w["id"], "label": w["label"], "stage": w["stage"], "note": w["note"], "missing": workflows.problems(w, info)}
        for w in flows.values()]}


class NewProject(BaseModel):
    name: str = Field("Untitled", max_length=80)


@app.get("/api/projects")
def projects():
    return store.list()


@app.post("/api/projects")
def new_project(p: NewProject):
    return store.create(p.name)


@app.get("/api/projects/{pid}")
def project(pid: str):
    return store.get(pid)


@app.get("/api/projects/{pid}/assets/{aid}")
def asset_file(pid: str, aid: str, download: bool = False):
    path = store.path(pid, aid)
    return FileResponse(path, media_type=MEDIA[path.suffix],
                        filename=path.name if download else None, headers={"Cache-Control": "private, max-age=86400"})


@app.get("/api/projects/{pid}/assets/{aid}/extra")
def asset_extra(pid: str, aid: str):
    return store.extra(pid, aid)


@app.post("/api/projects/{pid}/upload")
async def upload(pid: str, files: list[UploadFile]):
    store.get(pid)
    added = []
    for f in files:
        data = await f.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, f"{f.filename} is over 40 MB.")
        try:
            img = images.tidy(ImageOps.exif_transpose(images.from_bytes(data)))
        except (OSError, ValueError, Image.DecompressionBombError):
            raise HTTPException(400, f"{f.filename} is not a picture I can read.")
        img.thumbnail((2048, 2048))
        added.append(store.add(pid, "image", images.png(img), ".png", "upload", cutout=images.has_cutout(img),
                               width=img.width, height=img.height, name=(f.filename or "")[:120]))
    return added


def asset_id():
    return Field(None, pattern="^[0-9a-f]{12}$")


class Point(BaseModel):
    x: int = Field(ge=0, le=8192)
    y: int = Field(ge=0, le=8192)
    keep: bool = True


class Run(BaseModel):
    op: Literal["generate", "edit", "inpaint", "cutout", "complete", "views", "build", "print", "upscale", "detail"]
    workflow: str | None = None
    source: str | None = asset_id()
    prompt: str = Field("", max_length=6000)
    background: Literal["transparent", "plain", "any"] = "transparent"
    full_body: bool = True
    width: int = Field(1024, ge=512, le=2048, multiple_of=32)
    height: int = Field(1344, ge=512, le=2048, multiple_of=32)
    count: int = Field(1, ge=1, le=4)
    seed: int | None = Field(None, ge=0, lt=2**31 - 8)
    texture_seed: int | None = Field(None, ge=0, lt=2**31 - 8)
    mask: str | None = None
    text: str | None = Field(None, max_length=200)
    points: list[Point] | None = None
    views: list[Literal["left", "back", "right"]] | None = None
    left: str | None = asset_id()
    back: str | None = asset_id()
    right: str | None = asset_id()
    resolution: Literal[1024, 1536] = 1024
    faces: int = Field(200000, ge=2000, le=1000000)
    texture: Literal[1024, 2048, 4096] = 2048
    match_colours: bool = True
    delight: Literal[0, 0.5, 1] = 1
    level: Literal["gentle", "strong", "reimagine"] = "gentle"
    height_mm: float = Field(100, ge=10, le=500)
    min_mm: float = Field(0.8, ge=0.2, le=5)
    base: bool = True
    thicken: bool = False
    fill: bool = False
    bridge_mm: float = Field(10, ge=0, le=100)
    sharpen: bool = False
    rebuild: Literal[1536, 2048] | None = None


@app.post("/api/projects/{pid}/run")
async def run(pid: str, r: Run):
    store.get(pid)
    if r.op != "generate" and not r.source:
        raise HTTPException(400, "Pick a 3D model first." if r.op in ("print", "upscale") else "Pick a picture first.")
    if r.op == "generate" and not r.prompt.strip():
        raise HTTPException(400, "Describe the character or object first.")
    if r.op in ("edit", "inpaint") and not r.prompt.strip():
        raise HTTPException(400, "Say what should change.")
    for aid in filter(None, (r.source, r.left, r.back, r.right)):
        want = "model" if r.op in ("print", "upscale") else "image"
        if store.asset(pid, aid)["kind"] != want:
            raise HTTPException(400, "Pick a 3D model first." if want == "model" else "Pick a picture, not a 3D model.")
    params = r.model_dump(exclude_none=True, exclude={"op"})
    if r.op == "inpaint":
        try:
            params["mask"] = base64.b64decode((r.mask or "").split(",", 1)[-1], validate=True)
            images.from_bytes(params["mask"])
        except (binascii.Error, OSError):
            raise HTTPException(400, "Paint over the part you want changed first.")
    job = Job(pid, r.op, params)
    jobs[job.id] = job
    await queue.put(job)
    return job.view()


@app.get("/api/jobs")
def job_list(project: str):
    return [j.view() for j in jobs.values() if j.project == project][-20:]


@app.post("/api/jobs/{jid}/cancel")
def cancel(jid: str):
    if jid not in jobs:
        raise NotFound("No such job.")
    jobs[jid].cancelled = True
    return jobs[jid].view()


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True))
