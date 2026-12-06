"""HTTP-level tests of the studio server (run against a live instance)."""
import os
import sys
import time

import requests

BASE = os.environ.get("STUDIO_URL", "http://127.0.0.1:7860")
PW = os.environ.get("STUDIO_PASSWORD", "testpass12345")
SRC = sys.argv[1] if len(sys.argv) > 1 else "/tmp/studio_tests/sync30.mp4"
H = {"X-Studio-Request": "1"}
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + (f" - {detail}" if detail else ""), flush=True)


s = requests.Session()
# ---- auth / security
check("unauthenticated API is rejected", s.get(BASE + "/api/status").status_code == 401)
check("login without CSRF header rejected", s.post(BASE + "/api/login", json={"username": "studio", "password": PW}).status_code == 403)
r = s.post(BASE + "/api/login", json={"username": "studio", "password": "wrong"}, headers=H)
check("wrong password rejected", r.status_code == 401)
r = s.post(BASE + "/api/login", json={"username": "studio", "password": PW}, headers=H)
check("login works", r.status_code == 200 and "studio_session" in s.cookies)
check("cookie is HttpOnly + SameSite=Strict", "httponly" in r.headers.get("set-cookie", "").lower()
      and "samesite=strict" in r.headers.get("set-cookie", "").lower())
check("CSP header present", "default-src 'self'" in r.headers.get("content-security-policy", ""))
check("state change without CSRF header rejected", s.post(BASE + "/api/plan", json={}).status_code == 403)
st = s.get(BASE + "/api/status").json()
check("status endpoint", "gpu" in st, f"gpu={st['gpu']['name']} vidstab={st['vidstab']}")

# ---- upload validation
check("bad extension rejected", s.post(BASE + "/api/upload/init", json={"name": "x.exe", "size": 10}, headers=H).status_code == 400)
check("oversize rejected", s.post(BASE + "/api/upload/init", json={"name": "x.mp4", "size": 10 ** 15}, headers=H).status_code == 400)
fake = s.post(BASE + "/api/upload/init", json={"name": "fake.mp4", "size": 5}, headers=H).json()
s.put(BASE + f"/api/upload/{fake['id']}?offset=0", data=b"hello", headers=H)
m = s.post(BASE + f"/api/upload/{fake['id']}/finish", headers=H).json()
for _ in range(20):
    mm = s.get(BASE + f"/api/media/{m['id']}").json()
    if mm["state"] in ("ready", "error"):
        break
    time.sleep(0.5)
check("non-video content detected", mm["state"] == "error", mm.get("error", ""))

# ---- chunked + resumable upload
data = open(SRC, "rb").read()
init = s.post(BASE + "/api/upload/init", json={"name": "test clip.mp4", "size": len(data)}, headers=H).json()
uid = init["id"]
CH = 50_000
off = 0
first = True
while off < len(data):
    r = s.put(BASE + f"/api/upload/{uid}?offset={off}", data=data[off:off + CH], headers=H)
    off = r.json()["received"]
    if first:  # simulate a retried chunk with a stale offset -> server must answer 409 with its position
        r2 = s.put(BASE + f"/api/upload/{uid}?offset=0", data=data[:CH], headers=H)
        check("resume: stale offset answered with 409 + position", r2.status_code == 409 and r2.json()["received"] == off)
        first = False
m = s.post(BASE + f"/api/upload/{uid}/finish", headers=H).json()
for _ in range(60):
    mm = s.get(BASE + f"/api/media/{m['id']}").json()
    if mm["state"] == "ready" and mm.get("preview_state") in ("ready", "failed"):
        break
    time.sleep(0.5)
check("chunked upload -> ready media", mm["state"] == "ready", f"{mm['meta']['width']}x{mm['meta']['height']} "
      f"{mm['meta']['fps']}fps {mm['meta']['frames']} frames")
check("browser preview generated", mm.get("has_preview"))
r = s.get(BASE + f"/api/media/{m['id']}/preview", headers={"Range": "bytes=0-99"})
check("Range request on preview -> 206", r.status_code == 206 and len(r.content) == 100, r.headers.get("content-range"))

# ---- plan
p = s.post(BASE + "/api/plan", json={"media_id": m["id"], "settings": {"speed": 2, "fps": 120}}, headers=H).json()
check("plan 2x@120 from 30fps", p["out_frames"] == 240 and p["temporal"] == "rife", f"{p['out_frames']} frames, {p['ai_frames']} AI")
r = s.post(BASE + "/api/plan", json={"media_id": m["id"], "settings": {"speed": 100}}, headers=H)
check("invalid settings rejected with message", r.status_code == 400, r.json().get("error"))

# ---- job
j = s.post(BASE + "/api/jobs", json={"media_id": m["id"], "settings": {"speed": 2, "fps": 120,
           "stabilization": "light", "output_name": "server test"}}, headers=H).json()
t0 = time.time()
since = 0
logs = []
while True:
    jj = s.get(BASE + f"/api/jobs/{j['id']}?since={since}").json()
    logs += jj["logs"]
    since = jj["log_total"]
    if jj["status"] not in ("queued", "running"):
        break
    time.sleep(0.5)
check("job finished", jj["status"] == "done", jj.get("error") or f"{time.time() - t0:.1f}s")
check("incremental logs", len(logs) == since and len(logs) > 5, f"{len(logs)} lines")
check("validation passed", jj["result"]["validation"]["ok"])
r = s.get(BASE + f"/api/jobs/{j['id']}/download")
check("download", r.status_code == 200 and r.headers.get("content-disposition", "").startswith("attachment")
      and len(r.content) == jj["result"]["validation"]["size_bytes"], r.headers.get("content-disposition"))
r = s.get(BASE + f"/api/jobs/{j['id']}/preview", headers={"Range": "bytes=100-"})
check("output preview range", r.status_code == 206)
r = s.post(BASE + f"/api/jobs/{j['id']}/drive", headers=H).json()
check("save to Drive output folder", r.get("ok") and os.path.isfile("/tmp/fakedrive/out/server test.mp4"), r.get("path"))

# ---- drive restrictions
d = s.get(BASE + "/api/drive").json()
check("Drive listing shows only videos in the input folder", [f["name"] for f in d["files"]] == ["My shaky clip.mp4"])
r = s.post(BASE + "/api/drive/import", json={"name": "../secret.txt"}, headers=H)
check("path traversal blocked", r.status_code in (400, 404), str(r.status_code))
r = s.post(BASE + "/api/drive/import", json={"name": "/etc/passwd"}, headers=H)
check("absolute path blocked", r.status_code in (400, 404), str(r.status_code))
r = s.post(BASE + "/api/drive/import", json={"name": "My shaky clip.mp4"}, headers=H).json()
for _ in range(60):
    dm = s.get(BASE + f"/api/media/{r['id']}").json()
    if dm["state"] in ("ready", "error"):
        break
    time.sleep(0.5)
check("Drive import", dm["state"] == "ready", dm.get("error", ""))

# ---- cancel
j2 = s.post(BASE + "/api/jobs", json={"media_id": dm["id"], "settings": {"fps": 240, "stabilization": "strong"}},
            headers=H).json()
time.sleep(3)
s.post(BASE + f"/api/jobs/{j2['id']}/cancel", headers=H)
for _ in range(40):
    jj = s.get(BASE + f"/api/jobs/{j2['id']}").json()
    if jj["status"] not in ("queued", "running"):
        break
    time.sleep(0.5)
check("cancel running job", jj["status"] == "cancelled", jj["status"])
check("no leftover temp dir after cancel", not os.path.exists(f"/tmp/srv/jobs/{j2['id']}"))
check("unknown ids 404", s.get(BASE + "/api/jobs/zzzz").status_code == 404)
s.post(BASE + "/api/logout", headers=H)
check("logout invalidates session", s.get(BASE + "/api/status").status_code == 401)
print(f"\n{sum(r[1] for r in results)}/{len(results)} passed")
