# Photon-Sim

Photon-Sim is a simulator for photonic AI accelerator hardware — the class of chips that use light instead of electricity to perform the matrix multiplications at the core of neural network inference. It lets researchers and engineers explore the fundamental tradeoffs of photonic computing (accuracy vs. noise, throughput vs. power) without needing physical hardware.

## What it simulates

- **MZI mesh transfer matrices** via Clements (rectangular) and Reck (triangular) decompositions. Thermal phase drift can be added to a mesh, but the matmul, benchmark and MNIST results do not run through a mesh, so they include neither.
- **Analog impairments** — Gaussian thermal noise, shot noise, optical transmission loss, coupling/interface loss.
- **Output (ADC) quantization** to arbitrary bit widths (4 → 32).
- **Energy and latency models** for each component (laser, heaters, modulators, detectors, controllers) yielding TOPS, TOPS/W, and end-to-end latency.

## What it reports

For every simulation:

| Metric | Meaning |
|---|---|
| Throughput | GFLOPS and TOPS |
| Efficiency | TOPS/W — the key figure of merit for AI hardware |
| Latency | End-to-end ns including modulator, propagation, detector, ADC/DAC |
| Power | Per-component breakdown (laser, heaters, modulators, detectors, controller) |
| Accuracy | Mean absolute error, relative error, Frobenius error, SNR vs. ideal compute |

## Going beyond "just run one matmul"

Photon-Sim ships with tools that treat the photonic accelerator as a *system*, not just a matmul kernel:

- **Hardware-aware training.** A PyTorch trainer (`photon_sim.ml.HardwareAwareTrainer`) runs the simulator *in the forward pass* of every training step and uses a straight-through estimator so gradients flow through an ideal matmul. A noise curriculum (`NoiseInjectionSchedule`) ramps σ from 0 → deploy-noise. The result is a set of weights that tolerates the analog impairments they will see at inference time.
- **Auto-calibration.** `photon_sim.ml.calibrate_mesh` fits a ridge-regression compensation matrix from probe vectors, quantifying how much systematic error a real device could recover before retraining. Improvements are reported in dB.
- **Pareto design-space search.** `photon_sim.ml.sweep_design_space` grids (noise × precision × topology × size), runs the full simulator on each combination, and `pareto_frontier` marks the non-dominated set on the accuracy × TOPS/W plane.
- **Device presets.** Curated parameter sets (`photon_sim.ml.DEVICE_PRESETS`) represent published photonic accelerator designs and common research regimes.
- **MNIST end-to-end path.** A 784→256→128→10 MLP runs fully on simulated photonic layers; the drawable canvas in the UI lets you ship a hand-drawn digit through the photonic stack and a CPU reference simultaneously. It ships with trained weights: 97.8% photonic and 97.9% CPU accuracy on the 10,000 MNIST test images at noise σ 0.015, 8-bit. `OMP_NUM_THREADS=4 uv run python -m photon_sim.train_demo` retrains them (seed 0, 5 epochs, about 4 minutes).

## Stack

- **Core (`photon_sim/`)**: NumPy/SciPy physics models, the Clements/Reck decomposition, benchmark and energy models. PyTorch is used only for hardware-aware training.
- **Backend (`backend/app/`)**: FastAPI with modular routers (`/simulate`, `/benchmark`, `/sweep`, `/pareto`, `/calibrate`, `/presets`, `/mesh/visualize`, `/mnist/*`, `/train/*`). Pydantic schemas live in `backend/app/schemas.py`; per-request state (MNIST cache, trained weights) is owned by services in `backend/app/services/`.
- **Frontend (`frontend/`)**: Vite + React 18 + TypeScript, React Router for navigation, React Query for data fetching, Tailwind for styling, Recharts for visualization. Multi-page dashboard: Overview, Simulator, Sweep Lab, Pareto Explorer, MNIST Inference (drawable canvas), Mesh Visualizer (SVG), Hardware-Aware Training, Calibration, and Presets.

## Quick start

```bash
# 1. Install backend deps
uv sync

# 2. Quick CLI benchmark
uv run python -m photon_sim.benchmark --quick --output-dir results

# 3. Backend API
uv run uvicorn backend.app.main:app --reload --port 8000
# → http://localhost:8000/docs

# 4. Frontend
cd frontend
npm install
npm run dev
# → http://localhost:5173
```

## The core tradeoff

Photonic hardware is fast and efficient at low noise, but physical imperfections degrade accuracy. Photon-Sim lets you sweep noise and precision and immediately see how accuracy, throughput, and energy efficiency respond. With hardware-aware training, you can recover the accuracy lost to analog impairments; with the Pareto explorer, you can pick the configuration that best fits your accuracy / efficiency budget.

## Repository layout

```
photon_sim/               physics models, baseline CPU kernel, benchmarking
  ml/                     hardware-aware training, calibration, Pareto, presets
backend/app/              FastAPI service
  routers/                per-feature route groups
  services/               long-lived state (MNIST cache, trained weights)
  schemas.py              pydantic request/response models
frontend/                 Vite + React dashboard
  src/pages/              one component per route
  src/components/ui/      Card, Slider, Toggle, Metric, Button, NumberInput, ...
  src/components/visualization/  MZI mesh SVG + digit canvas
  src/api/client.ts       typed fetch wrapper
config/config.yaml        defaults for CLI and training
tests/                    pytest coverage for the core kernels
data/mnist/               MNIST IDX files (committed so the demo runs offline)
results/                  benchmark CSV/JSON exports
```

## References

- Shen et al., *Deep learning with coherent nanophotonic circuits*, Nature Photonics 11 (2017).
- Clements et al., *Optimal design for universal multiport interferometers*, Optica 3 (2016).
- Reck et al., *Experimental realization of any discrete unitary operator*, PRL 73 (1994).
- Harris et al., *Linear programmable nanophotonic processors*, Optica 5 (2018).

## License

MIT.
