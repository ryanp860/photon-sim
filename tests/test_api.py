"""
Smoke tests for the FastAPI service. We use TestClient directly rather than
booting uvicorn so tests are fast and hermetic.
"""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from backend.app.main import app


client = TestClient(app)


def test_health():
    r = client.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "version" in body


def test_topologies():
    r = client.get("/topologies")
    assert r.status_code == 200
    names = [t["name"] for t in r.json()]
    assert set(names) == {"clements", "reck"}


def test_simulate():
    r = client.post("/simulate", json={"matrix_size": 16, "noise_stddev": 0.0, "precision_bits": 16})
    assert r.status_code == 200
    body = r.json()
    # Noise-free, so the error is the default optical and coupling loss on both inputs
    assert body["relative_error"] == pytest.approx(1 - (0.95 * 0.98) ** 2, abs=0.015)
    assert body["num_mzis"] > 0


def test_simulate_honours_the_seed():
    def error(seed):
        r = client.post("/simulate", json={"matrix_size": 16, "seed": seed})
        return r.json()["relative_error"]

    assert error(1) == error(1)
    assert error(1) != error(2)


def test_sweep():
    r = client.post(
        "/sweep",
        json={
            "axis": {"variable": "noise", "values": [0.0, 0.05, 0.1]},
            "baseline": {"matrix_size": 16, "precision_bits": 16},
        },
    )
    assert r.status_code == 200
    points = r.json()["points"]
    assert len(points) == 3
    # accuracy should decrease monotonically as noise grows
    accs = [p["accuracy"] for p in points]
    assert accs[0] >= accs[-1]


def test_pareto_small_grid():
    r = client.post(
        "/pareto",
        json={
            "noise_levels": [0.0, 0.05],
            "precision_levels": [8, 16],
            "topologies": ["clements"],
            "matrix_sizes": [16],
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["num_evaluated"] == 4
    assert len(body["frontier_indices"]) >= 1


def test_presets():
    r = client.get("/presets")
    assert r.status_code == 200
    assert len(r.json()) >= 3


def test_mesh_visualize():
    r = client.post("/mesh/visualize", json={"size": 6, "topology": "clements"})
    assert r.status_code == 200
    body = r.json()
    assert body["num_mzis"] == len(body["nodes"])
    assert len(body["input_ports"]) == 6
