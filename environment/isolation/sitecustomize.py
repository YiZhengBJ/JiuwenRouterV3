"""P1.7 new-environment rerun: offline isolation + testbed activation.

Every container created by this Python process is forced to network_mode=none
(as in P1.7). Solve containers (created outside the official evaluation path)
additionally get:

  * bind mount of the matching read-only wheelhouse at /wheelhouse
  * bind mount of isolation/testbed-env.sh at /opt/testbed-env.sh
  * environment BASH_ENV=/opt/testbed-env.sh and offline PIP_* variables

so every agent `bash -c` shell defaults to the testbed interpreter and plain
`pip install` resolves from the offline wheelhouse. Official evaluation
containers created by swebench.harness.run_evaluation are left with the
original image environment.

Also retries host-side GitHub raw fetches used by SWE-bench's test-spec
builder. Only the host uses the proxy; every container is network_mode=none.
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
if str(PARENT) not in sys.path:
    sys.path.insert(0, str(PARENT))
import envpatch  # noqa: E402

FOLDERS = json.loads((HERE / "python_folders.json").read_text())
WHEEL_ROOT = os.environ.get("P17E_WHEELHOUSE") or str(PARENT.parent / "wheelhouse")
ACTIVATE = str(HERE / "testbed-env.sh")


def _frames():
    frame = sys._getframe()
    out = []
    while frame is not None:
        out.append((frame.f_globals.get("__name__", ""), frame.f_code.co_name))
        frame = frame.f_back
    return out


try:
    from docker.models.containers import ContainerCollection
except Exception:
    ContainerCollection = None

if ContainerCollection is not None:
    _orig_create = ContainerCollection.create

    def _create_patched(self, *args, **kw):
        kw["network_mode"] = "none"
        folder = None
        if not envpatch.is_eval_call(_frames()):
            folder = envpatch.apply_solve_env(kw, FOLDERS, WHEEL_ROOT, ACTIVATE)
        c = _orig_create(self, *args, **kw)
        spec = self.client.api.inspect_container(c.id)
        mode = spec["HostConfig"]["NetworkMode"]
        if mode != "none":
            c.remove(force=True)
            raise RuntimeError("offline Docker isolation failed")
        if os.environ.get("P17E_NETLOG"):
            row = dict(id=c.short_id, mode=mode, name=spec["Name"])
            if folder:
                row["wheelhouse"] = folder
            with open(os.environ["P17E_NETLOG"], "a") as f:
                f.write(json.dumps(row) + "\n")
        return c

    ContainerCollection.create = _create_patched

try:
    import requests
    import time

    _orig_get = requests.get

    def _get_retry(*args, **kwargs):
        last = None
        for attempt in range(5):
            try:
                return _orig_get(*args, **kwargs)
            except Exception as exc:  # retry transient TLS/proxy failures
                last = exc
                time.sleep(0.5 * (attempt + 1))
        raise last

    requests.get = _get_retry
except Exception:
    requests = None

if requests is not None:
    host_requirements = PARENT / "host_requirements"
    files = {
        "https://raw.githubusercontent.com/django/django/"
        + p.parent.name
        + "/tests/requirements/py3.txt": p
        for p in host_requirements.glob("*/py3.txt")
    }
    previous = requests.get

    def cached_get(url, *args, **kwargs):
        if url not in files:
            return previous(url, *args, **kwargs)
        r = requests.Response()
        r.url = url
        r.status_code = 200
        r.encoding = "utf-8"
        r._content = files[url].read_bytes()
        r._content_consumed = True
        print("host cached manifest", files[url].parent.name, flush=True)
        return r

    requests.get = cached_get
