"""Minimal async ComfyUI client. Never downloads models, never touches other apps' jobs."""
import asyncio
import hashlib
import time

import httpx

MEDIA_KEYS = ("filename", "subfolder", "type")


class ComfyError(Exception):
    pass


class Cancelled(Exception):
    pass


class Comfy:
    def __init__(self, base: str):
        self.base = base
        self.http = httpx.AsyncClient(base_url=base, timeout=60)

    async def get(self, path: str):
        try:
            r = await self.http.get(path)
        except httpx.HTTPError as e:
            raise ComfyError(f"ComfyUI is not answering at {self.base} ({type(e).__name__}).") from e
        r.raise_for_status()
        return r.json()

    async def upload(self, data: bytes, ext: str = ".png") -> str:
        """Upload into ComfyUI's temp folder and return the name its loader nodes understand."""
        name = hashlib.sha256(data).hexdigest()[:24] + ext
        r = await self.http.post(
            "/upload/image",
            files={"image": (name, data, "image/png" if ext == ".png" else "model/gltf-binary")},
            data={"type": "temp", "subfolder": "figment", "overwrite": "true"},
        )
        r.raise_for_status()
        j = r.json()
        return f"{j['subfolder']}/{j['name']} [temp]"

    async def run(self, graph: dict, job, label: str, limit: float = 1800) -> dict:
        """Submit a graph, wait, and return {node_id: [bytes | str, ...]}."""
        try:
            r = await self.http.post("/prompt", json={"prompt": graph, "client_id": "figment"})
        except httpx.HTTPError as e:
            raise ComfyError(f"ComfyUI is not answering at {self.base}.") from e
        if r.status_code != 200:
            raise ComfyError(describe_rejection(r))
        pid = r.json()["prompt_id"]
        start, missing = time.monotonic(), 0
        try:
            while True:
                if job.cancelled:
                    raise Cancelled
                hist = await self.get(f"/history/{pid}")
                if pid in hist:
                    break
                queue = await self.get("/queue")
                running = [q[1] for q in queue["queue_running"]]
                pending = [q[1] for q in queue["queue_pending"]]
                if pid in running:
                    job.message, missing = f"{label} ({time.monotonic() - start:.0f}s)", 0
                elif pid in pending:
                    job.message, missing = f"{label}: waiting behind another ComfyUI job", 0
                else:
                    missing += 1
                    if missing > 4:
                        raise ComfyError("ComfyUI lost the job. It may have restarted or crashed.")
                if time.monotonic() - start > limit:
                    raise ComfyError(f"{label} took longer than {limit:.0f}s.")
                await asyncio.sleep(1)
        except (Cancelled, ComfyError, asyncio.CancelledError):
            await self.cancel(pid)
            raise
        h = hist[pid]
        if h["status"]["status_str"] != "success":
            for kind, data in h["status"]["messages"]:
                if kind == "execution_error":
                    raise ComfyError(f"{data.get('node_type')}: {data.get('exception_message', '').strip()[:600]}")
            raise ComfyError("ComfyUI stopped the job.")
        return {nid: await self.collect(out) for nid, out in h["outputs"].items()}

    async def collect(self, out: dict) -> list:
        items = []
        for value in out.values():
            for v in value if isinstance(value, (list, tuple)) else []:
                if isinstance(v, dict) and "filename" in v:
                    r = await self.http.get("/view", params={k: v.get(k, "") for k in MEDIA_KEYS})
                    r.raise_for_status()
                    items.append(r.content)
                elif isinstance(v, str):
                    items.append(v)
        return items

    async def cancel(self, pid: str):
        # Both calls name our prompt id, so another app's job is never interrupted.
        try:
            await self.http.post("/queue", json={"delete": [pid]})
            await self.http.post("/interrupt", json={"prompt_id": pid})
        except httpx.HTTPError:
            pass


def describe_rejection(r: httpx.Response) -> str:
    try:
        j = r.json()
        parts = [j.get("error", {}).get("message", "")]
        for n in j.get("node_errors", {}).values():
            parts += [f"{n['class_type']}: {e['message']} {e.get('details', '')}" for e in n["errors"]]
        return "ComfyUI rejected the workflow. " + " | ".join(p for p in parts if p)[:800]
    except (ValueError, KeyError, AttributeError):
        return f"ComfyUI rejected the workflow ({r.status_code})."
