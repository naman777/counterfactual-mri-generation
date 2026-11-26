"""Check that the deployed workbench can read the frozen research inputs."""
from urllib.request import urlopen
import json

BASE = "http://127.0.0.1:3100"


def read(path):
    with urlopen(BASE + path, timeout=5) as response:
        return response.read()


health = json.loads(read("/api/health"))
assert health["status"] == "ok" and not health["demo_only"], health
assert health["slices"] and health["evidence_sets"] and all(health["models"].values()), health
assert b"MR-one" in read("/studio")
catalogue = json.loads(read("/api/slices"))
slice_id = catalogue["recommended_id"]
assert read(f"/api/slice/{slice_id}/image").startswith(b"\x89PNG")
for axis in ("field_strength", "manufacturer"):
    assert json.loads(read(f"/api/results/{axis}"))["items"]
with urlopen(BASE + "/api/paper", timeout=5) as response:
    assert response.read(5) == b"%PDF-"
print(json.dumps(health))
