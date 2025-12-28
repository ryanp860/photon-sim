# Photon-Sim

Photon-Sim is a photonic-inspired AI accelerator simulator for comparing CPU baselines and photonic matrix-multiply hardware across accuracy, speed, and power.

## Highlights

- Photonic matmul with noise, loss, and quantization models
- CPU baseline for apples-to-apples comparisons
- Benchmark suite with latency, GFLOPS, and estimated TOPS/W
- MNIST inference path built on photonic layers
- FastAPI backend with a Vite/React dashboard

## Quick Start

1. Ensure Python 3.9+ and install [uv](https://docs.astral.sh/uv/getting-started/installation/).
2. Install dependencies: `uv sync`
3. Run a quick benchmark: `uv run python -m photon_sim.benchmark --quick --output-dir results`
4. Launch the API: `uv run uvicorn backend.app.main:app --reload --port 8000`
5. (Optional) Start the UI: `cd frontend && npm install && npm run dev`

## Configuration

- Main settings live in `config/config.yaml` (matrix sizes, noise/precision, photonic loss, workload hyperparameters).
- Benchmark results write to `results/` by default and include CSV/JSON exports for accuracy, latency, and energy metrics.

## Repository Layout

- `photon_sim/` core simulation, photonic matmul, and benchmarking utilities
- `backend/` FastAPI service exposing simulation and benchmarking endpoints
- `frontend/` Vite/React dashboard components
- `tests/` pytest coverage for CPU baselines and photonic kernels
