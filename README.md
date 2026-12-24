# Photon-Sim

Photon-Sim is a simulator for photonic AI accelerator hardware — the class of chips that use light instead of electricity to perform the matrix multiplications at the core of neural network inference. It lets researchers and engineers explore the fundamental tradeoffs of photonic computing (accuracy vs. noise, throughput vs. power) without needing physical hardware.

## What it simulates

- **MZI mesh transfer matrices** via Clements (rectangular) and Reck (triangular) decompositions. Thermal phase drift can be added to a mesh, but the matmul, benchmark and MNIST results do not run through a mesh, so they include neither.
- **Analog impairments** — Gaussian thermal noise, shot noise, optical transmission loss, coupling/interface loss.
- **Output (ADC) quantization** to arbitrary bit widths (4 → 32).
- **Energy and latency models** for each component (laser, heaters, converters, modulators, detectors, controller) yielding TOPS, TOPS/W, and end-to-end latency. See the assumptions below.

## What it reports

For every simulation:

| Metric | Meaning |
|---|---|
| Throughput | Modelled TOPS. The `gflops` field of `/simulate`, `/sweep` and `/benchmark` is how fast your computer ran the simulation |
| Efficiency | TOPS/W — the key figure of merit for AI hardware |
| Latency | End-to-end ns: controller, DAC, modulator, propagation, detector, ADC |
| Power | Per-component breakdown (laser, heaters, modulators, detectors, controller) |
| Accuracy | Mean absolute error, relative error, Frobenius error, SNR vs. ideal compute |

### Throughput and energy assumptions

A mesh of size N does one matrix-vector product per input vector: N² multiplies and N² adds (N² MACs, counted as 2N² operations). A product of two N×N matrices takes N vectors. Vectors are pipelined, one per cycle of the slowest converter, modulator or detector stage (2 ns, the ADC, by default), and the controller is assumed never to limit the rate, so TOPS = 2N² × clock. The end-to-end latency is only the delay to the first result. TOPS/W divides by total power, and energy per operation is its inverse.

The power model prices one N×N unitary mesh. An arbitrary real matrix needs two meshes and a row of attenuators (its SVD), which it does not count, so treat TOPS/W as optimistic for general matrices. Power depends on size only: noise and precision change accuracy, not TOPS/W.

## Going beyond "just run one matmul"

Photon-Sim ships with tools that treat the photonic accelerator as a *system*, not just a matmul kernel:

- **Hardware-aware training.** A PyTorch trainer (`photon_sim.ml.HardwareAwareTrainer`) runs the simulator *in the forward pass* of every training step and uses a straight-through estimator so gradients flow through an ideal matmul. A noise curriculum (`NoiseInjectionSchedule`) ramps σ from 0 → deploy-noise. The weights are trained against the analog impairments they will see at inference time.
- **Auto-calibration.** `photon_sim.ml.calibrate_mesh` fits a ridge-regression compensation matrix from probe vectors, and reports in dB how much of the simulator's error that linear correction removes on those same probes.
- **Pareto design-space search.** `photon_sim.ml.sweep_design_space` grids (noise × precision × topology × size), runs the full simulator on each combination, and `pareto_frontier` marks the non-dominated set on the accuracy × TOPS/W plane. Noise and precision move only the accuracy axis.
- **Device presets.** Illustrative parameter sets (`photon_sim.ml.DEVICE_PRESETS`) for common research regimes; they are not measurements of any chip.
- **MNIST end-to-end path.** A 784→256→128→10 MLP whose matrix multiplies run on the simulator; the drawable canvas in the UI lets you ship a hand-drawn digit through the photonic stack and a CPU reference simultaneously. It ships with trained weights: 97.8% photonic and 97.9% CPU accuracy on the 10,000 MNIST test images at noise σ 0.015, 8-bit. `OMP_NUM_THREADS=4 uv run python -m photon_sim.train_demo` retrains them (seed 0, 5 epochs).

## Stack

- **Core (`photon_sim/`)**: NumPy/SciPy physics models, the Clements/Reck decomposition, benchmark and energy models. PyTorch is used only for hardware-aware training.
- **Backend (`backend/app/`)**: FastAPI with modular routers (`/simulate`, `/benchmark`, `/sweep`, `/pareto`, `/calibrate`, `/presets`, `/mesh/visualize`, `/mnist/*`, `/train/*`). Pydantic schemas live in `backend/app/schemas.py`; shared state (MNIST cache, trained weights) is owned by services in `backend/app/services/`.
- **Frontend (`frontend/`)**: Vite + React 18 + TypeScript, React Router for navigation, React Query for data fetching, Tailwind for styling, Recharts for visualization. Multi-page dashboard: Overview, Simulator, Sweep Lab, Pareto Explorer, MNIST Inference (drawable canvas), Mesh Visualizer (SVG), Hardware-Aware Training, Calibration, and Presets.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Node.js 18 or newer. `uv sync` installs PyTorch, which takes about 6 GB on Linux.

```bash
# 1. Install backend deps
uv sync

# 2. Quick CLI benchmark
uv run python -m photon_sim.benchmark --quick --output-dir results

# 3. Backend API
uv run uvicorn backend.app.main:app --reload --port 8000
# → http://localhost:8000/docs

# 4. Frontend, in a second terminal
cd frontend
npm install
npm run dev
# → http://localhost:5173
```

Run the tests with `uv run --extra dev pytest`.

## The core tradeoff

Photonic hardware promises speed and energy savings, but physical imperfections degrade accuracy. Photon-Sim lets you sweep noise and precision to see how accuracy responds, and matrix size to see how modelled throughput and energy efficiency respond. Hardware-aware training trains against the impairments, and the Pareto explorer shows which configurations are not beaten on both accuracy and efficiency.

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
tests/                    pytest coverage for the core kernels
data/mnist/               MNIST IDX files (committed so the demo runs offline)
results/                  benchmark CSV/JSON exports (made by the benchmark)
```

## References

- Shen et al., *Deep learning with coherent nanophotonic circuits*, Nature Photonics 11 (2017).
- Clements et al., *Optimal design for universal multiport interferometers*, Optica 3 (2016).
- Reck et al., *Experimental realization of any discrete unitary operator*, PRL 73 (1994).
- Harris et al., *Linear programmable nanophotonic processors*, Optica 5 (2018).

## License

MIT.
