"""
Smoke tests for the FastAPI service. We use TestClient directly rather than
booting uvicorn so tests are fast and hermetic.
"""

import numpy as np
import pytest
from scipy.stats import unitary_group

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services import mnist_service
from photon_sim.engine import save_weights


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


def test_simulate_rejects_the_unused_wdm_setting():
    r = client.post("/simulate", json={"matrix_size": 16, "num_wdm_channels": 16})
    assert r.status_code == 422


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


@pytest.mark.parametrize(
    "path, body",
    [
        ("/sweep", {"axis": {"variable": "optical_loss", "values": [0.1, 0.7]}}),
        ("/pareto", {"matrix_sizes": [0]}),
        ("/pareto", {"precision_levels": [99]}),
        ("/calibrate", {"matrix_size": 64, "num_probes": 32}),
    ],
)
def test_out_of_range_settings_are_rejected(path, body):
    assert client.post(path, json=body).status_code == 422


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


@pytest.mark.parametrize("topology, depth", [("clements", 6), ("reck", 9)])
def test_mesh_draws_a_real_decomposition(topology, depth):
    size = 6
    body = client.post("/mesh/visualize", json={"size": size, "topology": topology, "seed": 3}).json()
    T = np.eye(size, dtype=complex)
    used = set()
    for n in sorted(body["nodes"], key=lambda n: n["col"]):
        assert 0 <= n["row"] <= size - 2
        modes = {(n["col"], n["row"]), (n["col"], n["row"] + 1)}
        assert not used & modes  # one MZI per waveguide per column
        used |= modes
        c, s = np.cos(n["theta"]), np.sin(n["theta"]) * np.exp(1j * n["phi"])
        rows = [n["row"], n["row"] + 1]
        T[rows] = np.array([[c, s], [-s.conjugate(), c]]) @ T[rows]
    assert body["mesh_depth"] == depth
    # Only the output phase shifters, which are not drawn, separate the mesh from its matrix
    U = unitary_group.rvs(size, random_state=np.random.default_rng(3))
    left_over = U @ T.conj().T
    np.testing.assert_allclose(np.abs(left_over), np.eye(size), atol=1e-9)


def test_total_variation_is_bounded():
    tv = mnist_service.total_variation
    p = np.array([0.7, 0.2, 0.1])
    assert tv(p, p) == 0.0
    assert tv(p, np.array([0.5, 0.3, 0.2])) == pytest.approx(0.2)
    assert tv(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 1.0


def test_mnist_demo_ships_trained():
    r = client.post("/mnist/evaluate", json={"num_samples": 100, "use_hardware_aware_weights": False})
    assert r.status_code == 200
    assert r.json()["accuracy"] > 0.9
    assert r.json()["cpu_accuracy"] > 0.9


def test_trained_model_survives_a_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(mnist_service, "TRAINED_WEIGHTS", tmp_path / "trained.npz")
    weights = [(np.ones((784, 12)), np.zeros(12)), (np.ones((12, 10)), np.zeros(10))]
    mnist_service.MnistService().set_hw_aware_weights(weights, [784, 12, 10])
    restarted = mnist_service.MnistService()
    assert restarted.hw_aware_layer_sizes() == [784, 12, 10]
    restarted.clear_hw_aware_weights()
    assert mnist_service.MnistService().hw_aware_layer_sizes() is None


def test_unusable_trained_model_is_ignored(tmp_path, monkeypatch):
    path = tmp_path / "trained.npz"
    monkeypatch.setattr(mnist_service, "TRAINED_WEIGHTS", path)
    path.write_bytes(b"")
    assert mnist_service.MnistService().hw_aware_layer_sizes() is None
    save_weights(path, [(np.ones((784, 8)), np.zeros(8)), (np.ones((8, 20)), np.zeros(20))])
    assert mnist_service.MnistService().hw_aware_layer_sizes() is None
    assert client.post("/train/hardware-aware", json={"layer_sizes": [784, 8, 20]}).status_code == 422
