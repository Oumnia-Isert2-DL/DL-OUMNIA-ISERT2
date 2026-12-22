"""Exercise an isolated local Compose instance with the bundled RGB image."""

import json
import os
import time
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:" + os.getenv("STUDIO_PORT", "8769")


def get(path, body=None):
    with urllib.request.urlopen(BASE + path, data=body, timeout=120) as response:
        return response.read()


def api(path, body=None):
    return json.loads(get("/api/" + path, body))


def main():
    assert b"5G Planning Studio" in get("/")
    assert api("science")["epochs"] == 40
    for name, source in (
        ("architecture", "VGGNET Architecture.xml"),
        ("workflow", "Segmentation_Workflow.drawio.xml"),
    ):
        base = "/api/diagrams/" + name + "/"
        svg = Path(f"app/assets/{name}.svg").read_bytes()
        xml = (Path("docs/diagrams") / source).read_bytes()
        assert b"mxGraphModel" in xml and b"<svg" in svg
        assert get(base + "svg") == get(base + "svg?download=true") == svg
        assert get(base + "xml") == get(base + "xml?download=true") == xml
    assert api("active") is None, "Use a fresh, disposable container"
    scene = api("scenes?filename=demo.png", Path("app/assets/demo.png").read_bytes())
    path = "scenes/" + scene["id"]
    api(path + "/run", b"")
    for _ in range(300):
        status = api(path)
        if status["stage"] in ("complete", "error"):
            break
        time.sleep(0.25)
    assert status["stage"] == "complete", status["error"]
    result = status["result"]
    record = json.loads(Path("models/releases/v2.1/release.json").read_bytes())
    assert result["checkpoint_sha256"] == record["sha256"]
    assert result["device"] == "cpu" and result["pixels"] == 512 * 512
    assert all(row["pixels"] > 0 for row in result["classes"])
    raw = get("/api/" + path + "/exports/raw")
    assert raw.startswith(b"\x89PNG")
    survey = api(path + "/heights/json")
    assert survey["unresolved"] + survey["estimated"] > 0
    placement = api(path + "/placement/json")
    site = placement["recommendation"]
    assert site and "score" not in site and site["effective_tx_m"] == 25
    assert placement["geometry"]["method"] == "paved-barycenter"
    assert placement["geometry"]["mode"] == "assumed"
    rays = api(path + f"/los/json?x={site['x']}&y={site['y']}")
    assert survey["method"] == "studio-paved-otsu-roof-profiles"
    assert rays["geometry"]["method"] == "studio-supercover-geometric"
    assert rays["geometry"]["mode"] == "assumed"
    assert rays["geometry"]["building_height"] == 15 and rays["effective_tx_m"] == 25
    high = api(path + f"/los/json?x={site['x']}&y={site['y']}&mount=20&receiver=20")
    assert high["clear_fraction"] == 1
    assert rays["rays"] > 0 and rays["radius"] == 725
    assert raw == get("/api/" + path + "/exports/raw")
    health = api("health")
    assert (
        health["available"]
        and health["model_loads"] == 1
        and health["app_version"] == "V3.0.4"
    )
    print(
        health,
        result["seconds"],
        result["classes"],
        placement["geometry"]["mode"],
        site,
    )


if __name__ == "__main__":
    main()
