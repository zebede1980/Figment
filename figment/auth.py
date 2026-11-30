"""One login for the whole app. The hash and sessions live in <data>/auth.json; set the login with
`python -m figment.account`."""
import asyncio
import hashlib
import hmac
import html
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs, quote

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from pydantic import BaseModel, Field

COOKIE = "figment_session"
DAY = 24 * 60 * 60
SLIDING, ABSOLUTE = 30 * DAY, 90 * DAY
MAX_FAILS, FAIL_WINDOW = 5, 15 * 60
MIN_PASSWORD = 8
MAX_FORM = 4096
OPEN = {"/login", "/healthz"}
N, R, P = 2**15, 8, 1
PAGE = Path(__file__).parent / "login.html"


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    return f"scrypt${N}${R}${P}${salt.hex()}${_scrypt(password, salt, N, R, P).hex()}"


def check_password(password: str, stored: str) -> bool:
    _, n, r, p, salt, digest = stored.split("$")
    return hmac.compare_digest(_scrypt(password, bytes.fromhex(salt), int(n), int(r), int(p)), bytes.fromhex(digest))


def _scrypt(password, salt, n, r, p):
    return hashlib.scrypt(password.encode(), salt=salt, n=n, r=r, p=p, maxmem=128 * n * r * 2, dklen=32)


# checked when the username is wrong, so that takes as long as a wrong password
DECOY = hash_password(secrets.token_hex(16))


def tidy_user(name: str) -> str:
    # phone keyboards capitalise the first letter and add a space
    return name.strip().casefold()


def safe_next(path: str | None) -> str:
    """Only a path on this site, so the login cannot bounce someone elsewhere."""
    return path if path and re.fullmatch(r"/(?![/\\])[^\x00-\x20\x7f]*", path) else "/"


class Account:
    def __init__(self, file: Path):
        self.file, self.lock, self.seen, self.data = file, threading.RLock(), None, {}

    def load(self) -> dict:
        # the account command runs as a separate process, so notice when it changes the file
        with self.lock:
            try:
                stamp = self.file.stat().st_mtime_ns
            except FileNotFoundError:
                self.seen, self.data = None, {}
            else:
                if stamp != self.seen:
                    self.data, self.seen = json.loads(self.file.read_text(encoding="utf8")), stamp
            return self.data

    def save(self, data: dict):
        with self.lock:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.file.with_suffix(".tmp")
            tmp.write_text(json.dumps(data), encoding="utf8")
            os.chmod(tmp, 0o600)
            tmp.replace(self.file)
            self.data, self.seen = data, self.file.stat().st_mtime_ns

    @property
    def configured(self) -> bool:
        return bool(self.load().get("hash"))

    def set_login(self, user: str, password: str, keep: str | None = None):
        """Store a new login and sign out every session except `keep`."""
        with self.lock:
            mine = self.load().get("sessions", {}).get(_key(keep)) if keep else None
            self.save({"user": user.strip(), "hash": hash_password(password), "sessions": {_key(keep): mine} if mine else {}})

    def verify(self, user: str, password: str) -> bool:
        d = self.load()
        right_user = hmac.compare_digest(tidy_user(user).encode(), tidy_user(d.get("user", "")).encode())
        right_password = check_password(password, d["hash"] if right_user and d.get("hash") else DECOY)
        return right_user and right_password

    def start(self) -> str:
        token, now = secrets.token_urlsafe(32), time.time()
        with self.lock:
            d = dict(self.load())
            live = {k: s for k, s in d.get("sessions", {}).items() if s["expires"] > now}
            live[_key(token)] = {"created": now, "expires": now + SLIDING}
            self.save({**d, "sessions": live})
        return token

    def resolve(self, token: str | None) -> float | None:
        """When this session expires, or None if it is not valid. Regular use keeps it alive, up to a limit."""
        if not token:
            return None
        now = time.time()
        with self.lock:
            d = self.load()
            s = d.get("sessions", {}).get(_key(token))
            if not s or s["expires"] <= now:
                return None
            until = min(now + SLIDING, s["created"] + ABSOLUTE)
            if until - s["expires"] > DAY:  # at most one write a day
                s = {**s, "expires": until}
                self.save({**d, "sessions": {**d["sessions"], _key(token): s}})
            return s["expires"]

    def end(self, token: str | None):
        with self.lock:
            d = self.load()
            if token and _key(token) in d.get("sessions", {}):
                self.save({**d, "sessions": {k: s for k, s in d["sessions"].items() if k != _key(token)}})


def _key(token: str) -> str:
    # the file holds only hashes, so reading it does not give anyone a working session
    return hashlib.sha256(token.encode()).hexdigest()


class Limiter:
    def __init__(self):
        self.fails: dict[str, list[float]] = {}

    def blocked(self, ip: str) -> bool:
        since = time.time() - FAIL_WINDOW
        self.fails = {k: r for k, v in self.fails.items() if (r := [t for t in v if t > since])}
        return len(self.fails.get(ip, [])) >= MAX_FAILS

    def attempt(self, ip: str):
        self.fails.setdefault(ip, []).append(time.time())

    def succeeded(self, ip: str):
        self.fails.pop(ip, None)


class NewPassword(BaseModel):
    current: str = Field(max_length=1000)
    new: str = Field(min_length=MIN_PASSWORD, max_length=1000)


def install(app: FastAPI, account: Account, trust_proxy: bool) -> Limiter:
    limiter = Limiter()
    hashing = asyncio.Semaphore(2)  # each check takes about 32 MB for a moment

    def client(request: Request) -> str:
        forwarded = request.headers.get("x-forwarded-for", "") if trust_proxy else ""
        # the last entry is the one our own proxy added; earlier ones are whatever the visitor sent
        return forwarded.split(",")[-1].strip() or (request.client.host if request.client else "?")

    def https(request: Request) -> bool:
        return request.url.scheme == "https" or (trust_proxy and request.headers.get("x-forwarded-proto") == "https")

    def give_cookie(request: Request, response, token: str, expires: float):
        # Lax rather than Strict, so following a link here still finds you signed in
        response.set_cookie(COOKIE, token, max_age=max(0, int(expires - time.time())), path="/", httponly=True, samesite="lax", secure=https(request))

    async def verified(request: Request, user: str, password: str) -> bool | None:
        """None means too many attempts. The attempt is counted first, so parallel guesses cannot slip past the limit."""
        ip = client(request)
        if limiter.blocked(ip):
            return None
        limiter.attempt(ip)
        async with hashing:
            ok = await asyncio.to_thread(account.verify, user, password)
        if ok:
            limiter.succeeded(ip)
        return ok

    def page(next_path: str, error: str = "", status: int = 200) -> HTMLResponse:
        text = PAGE.read_text(encoding="utf8").replace("{{error}}", html.escape(error)).replace("{{next}}", html.escape(next_path))
        return HTMLResponse(text, status, headers={"Cache-Control": "no-store"})

    UNSET = "No login has been set yet. On the PC, run: docker exec -it figment python -m figment.account"

    @app.middleware("http")
    async def require_login(request: Request, call_next):
        token = request.cookies.get(COOKIE)
        path = request.url.path
        if path in OPEN:
            return await call_next(request)
        if not account.configured:
            return JSONResponse({"detail": UNSET}, 503) if path.startswith("/api/") else PlainTextResponse(UNSET, 503)
        expires = account.resolve(token)
        if expires is None:
            if path.startswith("/api/"):
                return JSONResponse({"detail": "Please sign in."}, 401)
            if request.method in ("GET", "HEAD"):
                where = path + (f"?{request.url.query}" if request.url.query else "")
                return RedirectResponse("/login?next=" + quote(where, safe=""), 303)
            return PlainTextResponse("Please sign in.", 401)
        response = await call_next(request)
        # keep the browser's copy of the cookie alive as the session is extended, but not one just signed out
        if path == "/" and not any(k == b"set-cookie" for k, _ in response.raw_headers):
            give_cookie(request, response, token, expires)
        return response

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.get("/login")
    def login_page(request: Request, next: str = "/"):
        if not account.configured:
            return page("/", UNSET, 503)
        if account.resolve(request.cookies.get(COOKIE)):
            return RedirectResponse(safe_next(next), 303)
        return page(safe_next(next))

    @app.post("/login")
    async def login(request: Request):
        if not account.configured:
            return page("/", UNSET, 503)
        body = b""
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_FORM:
                raise HTTPException(413, "Too much data.")
        try:
            form = {k: v[0] for k, v in parse_qs(body.decode(), keep_blank_values=True).items()}
        except (UnicodeDecodeError, ValueError):
            raise HTTPException(400, "Bad form.")
        where = safe_next(form.get("next"))
        ok = await verified(request, form.get("username", ""), form.get("password", ""))
        if ok is None:
            return page(where, "Too many attempts. Try again in 15 minutes.", 429)
        if not ok:
            return page(where, "Wrong username or password.", 401)
        response = RedirectResponse(where, 303)
        give_cookie(request, response, account.start(), time.time() + SLIDING)
        return response

    @app.post("/api/account/logout")
    def logout(request: Request):
        account.end(request.cookies.get(COOKIE))
        response = JSONResponse({"ok": True})
        response.delete_cookie(COOKIE, path="/")
        return response

    @app.get("/api/account")
    def who():
        return {"user": account.load()["user"]}

    @app.post("/api/account/password")
    async def change_password(request: Request, p: NewPassword):
        user = account.load()["user"]
        ok = await verified(request, user, p.current)
        if ok is None:
            raise HTTPException(429, "Too many attempts. Try again in 15 minutes.")
        if not ok:
            raise HTTPException(400, "Current password is incorrect.")
        async with hashing:
            await asyncio.to_thread(account.set_login, user, p.new, request.cookies.get(COOKIE))
        return {"ok": True}

    return limiter
