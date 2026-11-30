"""Deploy demo/ to Vercel production via the custom.vercel-api credential.
Usage: python3 deploy_vercel.py"""
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, "/opt/muse/skills/custom-connector-setup/bin")
from dynamic_credentials import add_surrogate_to_request, read_response_body

PROVIDER = "custom.vercel-api"
HOST = "api.vercel.com"
BASE = f"https://{HOST}"
TEAM = "team_MMXLOo6ugZsrpD4JCZPDXN8U"
PROJECT = "handwritten-digit-recognition"
DEMO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo")
FILES = ["index.html", "air.html", "weights.json"]


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        raise RuntimeError("redirect refused")


OPENER = urllib.request.build_opener(NoRedirect())


def call(method, path, body=None, raw=None, headers=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(BASE + path, data=data, method=method)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    add_surrogate_to_request(req, PROVIDER, allowed_hosts=[HOST])
    try:
        with OPENER.open(req, timeout=120) as resp:
            txt = read_response_body(resp).decode("utf-8", "replace")
            return resp.status, json.loads(txt) if txt else {}
    except urllib.error.HTTPError as e:
        txt = e.read().decode("utf-8", "replace")
        try:
            return e.code, json.loads(txt)
        except Exception:
            return e.code, {"raw": txt[:300]}


def main():
    status, proj = call("POST", f"/v10/projects?teamId={TEAM}", {"name": PROJECT})
    if status == 409 or (status >= 300 and "already exists" in json.dumps(proj)):
        status, proj = call("GET", f"/v9/projects/{PROJECT}?teamId={TEAM}")
        print("project exists:", proj.get("id"))
    elif status >= 300:
        print("create project failed:", status, json.dumps(proj)[:300]); sys.exit(1)
    else:
        print("project created:", proj.get("id"))

    file_refs = []
    for name in FILES:
        data = open(os.path.join(DEMO_DIR, name), "rb").read()
        digest = hashlib.sha1(data).hexdigest()
        st, resp = call("POST", f"/v2/files?teamId={TEAM}", raw=data,
                        headers={"Content-Type": "application/octet-stream", "x-vercel-digest": digest})
        if st >= 300:
            print("upload failed:", name, st, json.dumps(resp)[:300]); sys.exit(1)
        file_refs.append({"file": name, "sha": digest, "size": len(data)})
        print("uploaded:", name, len(data), digest[:10])

    st, dep = call("POST", f"/v13/deployments?teamId={TEAM}&forceNew=1",
                   {"name": PROJECT, "files": file_refs, "target": "production",
                    "projectSettings": {"framework": None}})
    if st >= 300:
        print("deployment failed:", st, json.dumps(dep)[:400]); sys.exit(1)
    dep_id = dep["id"]
    print("deployment:", dep_id, dep.get("url"))

    for _ in range(40):
        time.sleep(6)
        st, d = call("GET", f"/v13/deployments/{dep_id}?teamId={TEAM}")
        state = d.get("readyState")
        print("state:", state)
        if state == "READY":
            print("READY url:", d.get("url"))
            print("aliases:", d.get("alias", []))
            return
        if state in ("ERROR", "CANCELED"):
            print("FAILED:", json.dumps(d.get("error", {}))[:300]); sys.exit(1)


if __name__ == "__main__":
    main()
