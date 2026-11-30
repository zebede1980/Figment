import json
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from figment import auth, server

USER, PASSWORD = "sam", "test-password-1"


@pytest.fixture
def account(tmp_path):
    a = auth.Account(tmp_path / "auth.json")
    a.set_login("Sam", PASSWORD)
    return a


def client(account, trust_proxy=False, **kw):
    app = FastAPI()
    limiter = auth.install(app, account, trust_proxy)

    @app.get("/")
    def home():
        return {"home": True}

    @app.get("/api/thing")
    def thing():
        return {"secret": 1}

    @app.post("/other")
    def other():
        return {}

    c = TestClient(app, base_url=kw.pop("base_url", "http://localhost"), follow_redirects=False, **kw)
    c.limiter = limiter
    return c


def sign_in(c, user=USER, password=PASSWORD, **kw):
    return c.post("/login", data={"username": user, "password": password, **kw.pop("form", {})}, **kw)


def test_everything_needs_a_login(account):
    c = client(account)
    assert c.get("/api/thing").status_code == 401
    r = c.get("/?a=1&b=2")
    assert r.status_code == 303 and r.headers["location"] == "/login?next=%2F%3Fa%3D1%26b%3D2"
    assert c.post("/other").status_code == 401
    assert c.get("/healthz").json() == {"ok": True}
    for trick in ("/login/../api/thing", "/api/thing/", "//api/thing", "/healthz/../api/thing", "/LOGIN", "/login/"):
        assert c.get(trick).status_code != 200, trick


def test_every_real_route_is_gated(tmp_path, monkeypatch):
    monkeypatch.setattr(server.account, "file", tmp_path / "auth.json")
    server.account.set_login(USER, PASSWORD)
    with TestClient(server.app, base_url="http://localhost", follow_redirects=False) as c:
        for path in ("/api/status", "/api/projects", "/api/projects/ffffffffffff", "/api/projects/ffffffffffff/assets/ffffffffffff",
                     "/api/jobs?project=x", "/api/account"):
            assert c.get(path).status_code == 401, path
        for path in ("/", "/app.js", "/index.html", "/vendor/three/three.module.js"):
            assert c.get(path).status_code == 303, path
        for path in ("/api/projects", "/api/projects/ffffffffffff/run", "/api/projects/ffffffffffff/upload", "/api/jobs/x/cancel", "/api/account/password"):
            assert c.post(path).status_code == 401, path
        r = c.get("/login")
        assert r.status_code == 200 and r.headers["x-frame-options"] == "DENY" and r.headers["cache-control"] == "no-store"


def test_nothing_opens_until_a_login_is_set(tmp_path):
    c = client(auth.Account(tmp_path / "auth.json"))
    assert [c.get(p).status_code for p in ("/", "/api/thing", "/login")] == [503, 503, 503]
    assert sign_in(c, "", "").status_code == 503
    assert c.get("/healthz").status_code == 200


def test_signing_in_and_out(account):
    c = client(account)
    r = sign_in(c, "  sAM ")
    assert r.status_code == 303 and r.headers["location"] == "/"
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=lax" in cookie and "secure" not in cookie
    assert c.get("/api/thing").json() == {"secret": 1}
    assert c.get("/login").status_code == 303
    token = c.cookies[auth.COOKIE]
    assert c.post("/api/account/logout").status_code == 200
    c.cookies.set(auth.COOKIE, token)
    assert c.get("/api/thing").status_code == 401  # a copied cookie is dead too


@pytest.mark.parametrize("user,password", [(USER, "wrong"), ("someone", PASSWORD), ("", ""), (USER, ""), (USER, PASSWORD + " "), (USER, PASSWORD.upper())])
def test_wrong_details_are_refused(account, user, password):
    c = client(account)
    assert sign_in(c, user, password).status_code == 401
    assert auth.COOKIE not in c.cookies


def test_five_failures_block_even_the_right_password(account):
    c = client(account)
    assert [sign_in(c, password="nope").status_code for _ in range(6)] == [401] * 5 + [429]
    assert sign_in(c).status_code == 429
    c.limiter.fails = {k: [t - auth.FAIL_WINDOW - 1 for t in v] for k, v in c.limiter.fails.items()}
    assert sign_in(c).status_code == 303


def test_the_limit_cannot_be_dodged_by_faking_the_address(account):
    c = client(account, trust_proxy=True)
    codes = [sign_in(c, password="nope", headers={"x-forwarded-for": f"10.0.0.{i}, 203.0.113.9"}).status_code for i in range(6)]
    assert codes == [401] * 5 + [429]
    assert sign_in(c, headers={"x-forwarded-for": "203.0.113.10"}).status_code == 303
    c = client(account, trust_proxy=False)
    codes = [sign_in(c, password="nope", headers={"x-forwarded-for": f"10.0.0.{i}"}).status_code for i in range(6)]
    assert codes == [401] * 5 + [429]


def test_cookie_is_secure_behind_https(account):
    c = client(account, trust_proxy=True)
    assert "secure" in sign_in(c, headers={"x-forwarded-proto": "https"}).headers["set-cookie"].lower()


@pytest.mark.parametrize("bad", ["//evil.example", "/\\evil.example", "https://evil.example", "/a\r\nSet-Cookie: x=1", "javascript:alert(1)", "", "/ x"])
def test_next_stays_on_this_site(account, bad):
    assert auth.safe_next(bad) == "/"
    assert sign_in(client(account), form={"next": bad}).headers["location"] == "/"


def test_next_is_escaped_in_the_page(account):
    r = client(account).get("/login", params={"next": '/"><script>alert(1)</script>'})
    assert "<script>" not in r.text


def test_sessions_slide_but_not_for_ever(account, monkeypatch):
    c = client(account)
    sign_in(c)
    real, t0 = time.time, time.time()
    for days, ok in ((20, True), (45, True), (70, True), (89, True), (91, False)):
        monkeypatch.setattr(auth.time, "time", lambda d=days: t0 + d * auth.DAY)
        assert (c.get("/api/thing", headers={"cookie": f"{auth.COOKIE}={c.cookies.get(auth.COOKIE, '')}"}).status_code == 200) is ok, days
    monkeypatch.setattr(auth.time, "time", real)


def test_unused_session_expires(account, monkeypatch):
    token = account.start()
    later = time.time() + auth.SLIDING + 1
    monkeypatch.setattr(auth.time, "time", lambda: later)
    assert account.resolve(token) is None


def test_changing_the_password_signs_out_others(account):
    mine, other = client(account), client(account)
    sign_in(mine)
    sign_in(other)
    assert mine.post("/api/account/password", json={"current": "wrong", "new": "brand-new-pass"}).status_code == 400
    assert mine.post("/api/account/password", json={"current": PASSWORD, "new": "short"}).status_code == 422
    assert mine.post("/api/account/password", json={"current": PASSWORD, "new": "brand-new-pass"}).status_code == 200
    assert mine.get("/api/thing").status_code == 200
    assert other.get("/api/thing").status_code == 401
    fresh = client(account)
    assert sign_in(fresh).status_code == 401 and sign_in(fresh, password="brand-new-pass").status_code == 303


def test_account_command_in_another_process_takes_effect(account):
    c = client(account)
    sign_in(c)
    time.sleep(0.02)
    auth.Account(account.file).set_login("sam", "reset-from-command")
    assert c.get("/api/thing").status_code == 401
    assert sign_in(c, password="reset-from-command").status_code == 303


def test_file_holds_no_password_or_usable_token(account):
    token = account.start()
    raw = account.file.read_text()
    assert PASSWORD not in raw and token not in raw and json.loads(raw)["hash"].startswith("scrypt$")


def test_huge_login_body_is_refused(account):
    assert client(account).post("/login", content=b"x" * 10000).status_code == 413
