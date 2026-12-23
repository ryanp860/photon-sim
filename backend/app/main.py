"""
Photon-Sim API
==============

FastAPI entrypoint. Mounts the routers that make up the Photon-Sim public API:

  /simulate          - run one photonic matmul with noise, loss and quantization
  /benchmark         - timed sweeps across matrix sizes
  /sweep             - 1-D parameter sweeps (noise, precision, size, ...)
  /pareto            - grid design-space search with Pareto frontier
  /calibrate         - ridge-regression mesh calibration
  /presets           - curated device profiles
  /mesh/visualize    - MZI mesh graph for frontend visualization
  /mnist/*           - digit inference & accuracy evaluation on MNIST
  /train/*           - hardware-aware training (STE + noise curriculum)
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the repo root is on sys.path when running with uvicorn
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from photon_sim import __version__ as photon_sim_version

from .routers import (
    benchmark,
    calibrate,
    mesh,
    mnist,
    pareto,
    presets,
    simulate,
    sweep,
    train,
)
from .schemas import HealthResponse
from .services.mnist_service import get_mnist_service


app = FastAPI(
    title="Photon-Sim API",
    description=(
        "Photonic AI accelerator simulator. Models loss, noise and quantization, "
        "draws MZI meshes (Clements/Reck), and estimates TOPS/W. Exposes "
        "hardware-aware training and design-space exploration for researchers."
    ),
    version=photon_sim_version,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(simulate.router)
app.include_router(benchmark.router)
app.include_router(sweep.router)
app.include_router(pareto.router)
app.include_router(calibrate.router)
app.include_router(presets.router)
app.include_router(mesh.router)
app.include_router(mnist.router)
app.include_router(train.router)


@app.get("/", response_model=HealthResponse)
async def health() -> HealthResponse:
    try:
        import torch  # noqa: F401
        torch_ok = True
    except Exception:
        torch_ok = False

    service = get_mnist_service()
    return HealthResponse(
        status="ok",
        version=photon_sim_version,
        torch_available=torch_ok,
        mnist_ready=service._data is not None,
        hardware_aware_weights_ready=service.has_hw_aware_weights(),
        hardware_aware_layer_sizes=service.hw_aware_layer_sizes(),
    )


@app.get("/topologies")
async def topologies() -> list[dict]:
    return [
        {
            "name": "clements",
            "description": "Clements rectangular mesh — compact, depth ~N.",
            "mesh_type": "rectangular",
            "num_mzis_formula": "N(N-1)/2",
            "mesh_depth_formula": "N",
        },
        {
            "name": "reck",
            "description": "Reck triangular mesh — classic, depth ~2N-3.",
            "mesh_type": "triangular",
            "num_mzis_formula": "N(N-1)/2",
            "mesh_depth_formula": "2N-3",
        },
    ]


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=8000, reload=True)
