import os
import sys
import py_compile
import urllib.request

TARGET = "/app/handler.py"
URL = os.environ.get("HANDLER_URL", "").strip()
TOKEN = os.environ.get("GITHUB_TOKEN", "").strip()

if URL:
    print(f"Fetching latest handler from {URL}...", flush=True)
    tmp = "/tmp/handler_remote.py"
    try:
        headers = {"Cache-Control": "no-cache"}
        if TOKEN:
            headers["Authorization"] = f"Bearer {TOKEN}"
        req = urllib.request.Request(URL, headers=headers)
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        with open(tmp, "wb") as f:
            f.write(data)
        py_compile.compile(tmp, doraise=True)
        os.replace(tmp, TARGET)
        print("Loaded remote handler.py successfully.", flush=True)
    except Exception as exc:
        print(f"WARNING: Remote handler failed ({exc}); using baked-in handler.py.", flush=True)

os.execv(sys.executable, [sys.executable, "-u", TARGET])
