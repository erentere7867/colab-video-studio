"""
Password gate in front of ComfyUI (which has no authentication of its own).

    browser --HTTPS--> Cloudflare quick tunnel --> this proxy (127.0.0.1:7861) --> ComfyUI (127.0.0.1:8188)

Same username/password as the studio. Session cookie is an HMAC-signed token (HttpOnly, SameSite=Lax so
ComfyUI's own fetch/websocket calls carry it). HTTP and websocket traffic are passed through unchanged; the
original Host/Origin headers are forwarded so ComfyUI's same-origin checks keep working.
"""
import argparse
import asyncio
import hashlib
import hmac
import html
import os
import secrets
import time

import aiohttp
from aiohttp import web

USER = os.environ.get("STUDIO_USER", "studio")
PASSWORD = os.environ.get("STUDIO_PASSWORD", "")
SECRET = secrets.token_bytes(32)
COOKIE = "cvs_comfy"
HOURS = 24
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "content-length", "content-encoding"}
FAILS: dict = {}

LOGIN_PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,
initial-scale=1"><meta name="robots" content="noindex"><title>Video generation - sign in</title><style>
body{margin:0;min-height:100vh;display:grid;place-items:center;background:#0b0d11;color:#e7eaf0;
font:15px system-ui,-apple-system,Segoe UI,Roboto,sans-serif}form{width:min(360px,90vw);background:#14181f;
border:1px solid #242b36;border-radius:16px;padding:26px}h1{font-size:18px;margin:0 0 4px}p{color:#8b94a5;
font-size:13px;margin:0 0 18px}label{display:block;font-size:12px;color:#8b94a5;margin:0 0 12px}input{width:100%;
box-sizing:border-box;margin-top:6px;background:#101318;border:1px solid #2e3644;border-radius:8px;
padding:10px;color:#e7eaf0;font:inherit}button{width:100%;padding:11px;border:0;border-radius:10px;
background:linear-gradient(180deg,#ff9a52,#ff7a2a);color:#1a0d03;font-weight:700;font-size:15px;cursor:pointer}
.e{color:#ff5d5d;font-size:13px;min-height:1em;margin-top:10px}</style></head><body>
<form method="post" action="/__login"><h1>Cloud Video Studio &middot; Generate</h1><p>ComfyUI + MiniMax-H3.
Same login as the studio.</p><label>Username<input name="username" autocomplete="username" required></label>
<label>Password<input name="password" type="password" autocomplete="current-password" required></label>
<input type="hidden" name="next" value="{next}"><button>Sign in</button><div class="e">{err}</div></form>
</body></html>"""


def _token():
    exp = str(int(time.time() + HOURS * 3600))
    sig = hmac.new(SECRET, exp.encode(), hashlib.sha256).hexdigest()
    return f"{exp}.{sig}"


def _valid(tok: str) -> bool:
    try:
        exp, sig = tok.split(".", 1)
        good = hmac.new(SECRET, exp.encode(), hashlib.sha256).hexdigest()
        return hmac.compare_digest(sig, good) and int(exp) > time.time()
    except Exception:
        return False


def _ip(req):
    return req.headers.get("cf-connecting-ip") or req.remote or "?"


async def login_get(req):
    nxt = req.query.get("next", "/")
    nxt = nxt if nxt.startswith("/") and not nxt.startswith("//") else "/"
    return web.Response(text=LOGIN_PAGE.replace("{next}", html.escape(nxt)).replace("{err}", ""),
                        content_type="text/html")


async def login_post(req):
    ip = _ip(req)
    now = time.time()
    FAILS[ip] = [t for t in FAILS.get(ip, []) if now - t < 600]
    form = await req.post()
    nxt = str(form.get("next", "/"))
    nxt = nxt if nxt.startswith("/") and not nxt.startswith("//") else "/"
    if len(FAILS[ip]) >= 8:
        return web.Response(status=429, text="Too many failed attempts. Wait a few minutes.")
    ok = hmac.compare_digest(str(form.get("username", "")).encode(), USER.encode()) & \
        hmac.compare_digest(str(form.get("password", "")).encode(), PASSWORD.encode())
    if not ok:
        FAILS[ip].append(now)
        await asyncio.sleep(0.8)
        page = LOGIN_PAGE.replace("{next}", html.escape(nxt)).replace("{err}", "Wrong username or password")
        return web.Response(status=401, text=page, content_type="text/html")
    resp = web.HTTPFound(nxt)
    secure = req.headers.get("x-forwarded-proto", req.scheme) == "https"
    resp.set_cookie(COOKIE, _token(), max_age=HOURS * 3600, httponly=True, samesite="Lax", secure=secure, path="/")
    return resp


async def logout(req):
    resp = web.HTTPFound("/__login")
    resp.del_cookie(COOKIE, path="/")
    return resp


def make_app(upstream: str):
    async def on_startup(app):
        app["client"] = aiohttp.ClientSession(auto_decompress=False, timeout=aiohttp.ClientTimeout(total=None))

    async def on_cleanup(app):
        await app["client"].close()

    @web.middleware
    async def gate(req, handler):
        if req.path in ("/__login", "/__logout", "/__health"):
            return await handler(req)
        if not _valid(req.cookies.get(COOKIE, "")):
            if req.method == "GET" and "text/html" in req.headers.get("accept", ""):
                raise web.HTTPFound("/__login?next=" + req.path_qs.replace("&", "%26"))
            return web.Response(status=401, text="Not authenticated")
        return await handler(req)

    async def health(req):
        return web.json_response({"ok": True})

    async def proxy(req):
        url = upstream + req.path_qs
        fwd = {k: v for k, v in req.headers.items() if k.lower() not in HOP and k.lower() != "cookie"}
        # keep ComfyUI's own cookies (none by default) but never pass our session cookie upstream
        other = "; ".join(f"{k}={v}" for k, v in req.cookies.items() if k != COOKIE)
        if other:
            fwd["Cookie"] = other
        if req.headers.get("upgrade", "").lower() == "websocket":
            ws_client = web.WebSocketResponse(max_msg_size=0, autoping=True)
            await ws_client.prepare(req)
            ws_headers = {k: v for k, v in fwd.items()
                          if k.lower() not in ("sec-websocket-key", "sec-websocket-version",
                                               "sec-websocket-extensions", "sec-websocket-protocol")}
            async with req.app["client"].ws_connect(url, headers=ws_headers, max_msg_size=0) as ws_up:
                async def c2u():
                    async for msg in ws_client:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            await ws_up.send_str(msg.data)
                        elif msg.type == aiohttp.WSMsgType.BINARY:
                            await ws_up.send_bytes(msg.data)
                        else:
                            break

                async def u2c():
                    async for msg in ws_up:
                        if msg.type == aiohttp.WSMsgType.TEXT:
                            await ws_client.send_str(msg.data)
                        elif msg.type == aiohttp.WSMsgType.BINARY:
                            await ws_client.send_bytes(msg.data)
                        else:
                            break
                tasks = [asyncio.ensure_future(c2u()), asyncio.ensure_future(u2c())]
                await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for t in tasks:
                    t.cancel()
            await ws_client.close()
            return ws_client
        data = req.content if req.body_exists else None
        try:
            async with req.app["client"].request(req.method, url, headers=fwd, data=data,
                                                 allow_redirects=False) as up:
                headers = {k: v for k, v in up.headers.items() if k.lower() not in HOP}
                if up.headers.get("content-encoding"):
                    headers["Content-Encoding"] = up.headers["content-encoding"]
                headers["X-Content-Type-Options"] = "nosniff"
                headers["Referrer-Policy"] = "no-referrer"
                resp = web.StreamResponse(status=up.status, headers=headers)
                await resp.prepare(req)
                async for chunk in up.content.iter_chunked(256 * 1024):
                    await resp.write(chunk)
                await resp.write_eof()
                return resp
        except aiohttp.ClientConnectorError:
            return web.Response(status=502, text="ComfyUI is not running (yet). Wait a moment and reload.")

    app = web.Application(middlewares=[gate], client_max_size=1024 ** 3)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/__login", login_get)
    app.router.add_post("/__login", login_post)
    app.router.add_get("/__logout", logout)
    app.router.add_get("/__health", health)
    app.router.add_route("*", "/{tail:.*}", proxy)
    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--upstream", default="http://127.0.0.1:8188")
    a = ap.parse_args()
    if len(PASSWORD) < 8:
        raise SystemExit("STUDIO_PASSWORD must be set")
    web.run_app(make_app(a.upstream.rstrip("/")), host="127.0.0.1", port=a.port, access_log=None)
