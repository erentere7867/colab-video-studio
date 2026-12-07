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
# ---- v3 tools: smart speed, captions, tracking, use-as-source, frame grab, generated-video import
SMART = os.environ.get("STUDIO_TEST_SMART_SRC", "/tmp/studio_tests_final/smart30.mp4")
SUBJ = os.environ.get("STUDIO_TEST_SUBJECT_SRC", "/tmp/tt/subject.mp4")


def upload(path, name):
    data = open(path, "rb").read()
    u = s.post(BASE + "/api/upload/init", json={"name": name, "size": len(data)}, headers=H).json()
    s.put(BASE + f"/api/upload/{u['id']}?offset=0", data=data, headers=H)
    mm = s.post(BASE + f"/api/upload/{u['id']}/finish", headers=H).json()
    for _ in range(60):
        mm = s.get(BASE + f"/api/media/{mm['id']}").json()
        if mm["state"] == "ready":
            return mm
        time.sleep(0.5)
    return mm


def wait(jid, t=600):
    t0 = time.time()
    while time.time() - t0 < t:
        jj = s.get(BASE + f"/api/jobs/{jid}").json()
        if jj["status"] not in ("queued", "running"):
            return jj
        time.sleep(0.5)
    return jj


if os.path.isfile(SMART):
    sm = upload(SMART, "smart clip.mp4")
    p = s.post(BASE + "/api/plan", json={"media_id": sm["id"], "settings": {"speed_mode": "smart", "fps": 30}}, headers=H).json()
    check("smart speed plan", p.get("smart") and p.get("temporal") == "smart", str(p.get("warnings"))[:120])
    j = s.post(BASE + "/api/jobs", json={"media_id": sm["id"], "settings": {"speed_mode": "smart", "fps": 30,
               "smart_idle_speed": 8}}, headers=H).json()
    jj = wait(j["id"])
    check("smart speed job", jj["status"] == "done" and jj["result"]["validation"]["ok"],
          jj.get("error") or f"{jj['plan']['out_duration']:.2f}s output, {jj['plan'].get('active_pct')}% active")
if os.path.isfile(SUBJ):
    sj = upload(SUBJ, "subject.mp4")
    r = s.get(BASE + f"/api/media/{sj['id']}/frame?t=1.0")
    check("frame grab for tapping", r.status_code == 200 and r.content[:2] == b"\xff\xd8", f"{len(r.content)} bytes jpeg")
    r = s.post(BASE + "/api/tools/track", json={"media_id": sj["id"], "points": []}, headers=H)
    check("track without a tap rejected", r.status_code == 400, r.json().get("error") or r.json().get("detail"))
    j = s.post(BASE + "/api/tools/track", json={"media_id": sj["id"], "time": 0, "points": [[0.5, 0.5, 1]],
               "effect": "follow", "aspect": "9:16", "model": "base"}, headers=H).json()
    jj = wait(j["id"])
    check("track job (follow 9:16)", jj["status"] == "done" and jj["plan"]["height"] > jj["plan"]["width"],
          jj.get("error") or f"{jj['plan']['width']}x{jj['plan']['height']}")
    j2 = s.post(BASE + "/api/tools/track", json={"media_id": sj["id"], "time": 0, "points": [[0.5, 0.5, 1]],
                "effect": "label", "text": "Ali", "model": "base"}, headers=H).json()
    jj2 = wait(j2["id"])
    logs = s.get(BASE + f"/api/jobs/{j2['id']}?since=0").json()["logs"]
    check("second effect re-uses the tracking", jj2["status"] == "done" and any("Re-using" in l for l in logs))
    st_ = s.get(BASE + "/api/status").json()
    check("status lists SAM 3.1 as default tracker", "sam3.1" in st_["sam_models"] and st_.get("sam_default") == "sam3.1"
          and st_["tools"].get("sam31") == "ready", str(st_.get("sam_default")))
    r = s.post(BASE + "/api/tools/track", json={"media_id": sj["id"], "prompt": "red box", "model": "base"}, headers=H)
    check("text prompt with SAM 2.1 rejected", r.status_code == 400, r.json().get("error"))
    j3 = s.post(BASE + "/api/tools/track", json={"media_id": sj["id"], "time": 0, "prompt": "red box\u0000",
                "effect": "blur", "blur_style": "pixelate"}, headers=H).json()
    jj3 = wait(j3["id"])
    logs3 = s.get(BASE + f"/api/jobs/{j3['id']}?since=0").json()["logs"]
    check("SAM 3.1 text-prompt track job (blur)", jj3["status"] == "done" and any("fake SAM 3.1" in l for l in logs3),
          jj3.get("error") or "done")
    tm = s.post(BASE + f"/api/jobs/{j['id']}/to_media", headers=H).json()
    check("use result as source", tm.get("source") == "result", tm.get("name"))
    tj = s.post(BASE + "/api/tools/transcribe", json={"media_id": sj["id"], "model": "large-v3-turbo"}, headers=H).json()
    tjj = wait(tj["id"])
    tr = s.get(BASE + f"/api/jobs/{tj['id']}/transcript").json()
    check("transcribe job + editable transcript", tjj["status"] == "done" and len(tr["groups"]) >= 1,
          " | ".join(g["text"] for g in tr["groups"]))
    texts = [g["text"] for g in tr["groups"]]
    texts[0] = texts[0].replace("test", "TEST")
    cj = s.post(BASE + "/api/tools/captions", json={"media_id": sj["id"], "transcript_job": tj["id"], "texts": texts,
                "style": "hormozi", "position": "middle", "size": 1.2, "highlight": "#00FF88"}, headers=H).json()
    cjj = wait(cj["id"])
    srt = s.get(BASE + f"/api/jobs/{cj['id']}/file/srt")
    check("captions job + SRT download", cjj["status"] == "done" and srt.status_code == 200 and "TEST" in srt.text,
          cjj.get("error") or srt.text.splitlines()[2] if srt.status_code == 200 else str(srt.status_code))
    r = s.post(BASE + "/api/tools/captions", json={"media_id": sm["id"] if os.path.isfile(SMART) else sj["id"],
               "transcript_job": tj["id"]}, headers=H)
    check("transcript of another video rejected", r.status_code == 400 or not os.path.isfile(SMART))
COMFY_OUT = os.environ.get("STUDIO_COMFY_OUT")
if COMFY_OUT:
    d = s.get(BASE + "/api/comfy").json()
    check("generated videos listed", d["enabled"] and any(f["name"].endswith(".mp4") for f in d["files"]),
          ", ".join(f["name"] for f in d["files"]))
    r = s.post(BASE + "/api/comfy/import", json={"name": "../../etc/passwd"}, headers=H)
    check("generated import path traversal blocked", r.status_code == 400)
    if d["files"]:
        mm = s.post(BASE + "/api/comfy/import", json={"name": d["files"][0]["name"]}, headers=H).json()
        check("import a generated video", mm.get("source") == "generated", mm.get("name"))
    st = s.get(BASE + "/api/status").json()
    check("generate link exposed in status", st["comfy"]["url"] == "https://example-gen.trycloudflare.com")

s.post(BASE + "/api/logout", headers=H)
check("logout invalidates session", s.get(BASE + "/api/status").status_code == 401)
print(f"\n{sum(r[1] for r in results)}/{len(results)} passed")
