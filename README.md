# Photonic AI Accelerator Simulator

An AI accelerator simulator inspired by photonic computing chips, comparing performance and accuracy of AI workloads between CPU baseline and photonic-inspired accelerators.

## Features

- **CPU Baseline**: Standard NumPy matrix multiplication for baseline comparison
- **Photonic Simulator**: FFT-based computation with noise injection and precision constraints
- **AI Workload**: MNIST classifier for end-to-end testing
- **Comprehensive Benchmarking**: Speed, accuracy, and tradeoff analysis
- **Visualization**: Matplotlib/Seaborn plots for result analysis

## Project Structure

photonic-ai-simulator/
├── .python-version          # NEW: Python version specification
├── pyproject.toml           # MODIFIED: Now the single source of truth
├── uv.lock                  # AUTO-GENERATED: Lockfile for reproducibility
├── .gitignore
├── README.md
├── config/
├── src/
│   ├── __init__.py
│   ├── main.py             # MOVED from root
│   ├── baseline_cpu.py
│   ├── photonic_sim.py
│   ├── ai_workload.py
│   ├── benchmark.py
│   ├── visualize.py
│   └── utils.py
├── tests/
├── results/
└── notebooks/

text

## Installation

# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh
# Or on Windows: 
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# Clone the repository
git clone https://github.com/ryanp860/Accelerator-Sim.git
cd photonic-ai-simulator

# Initialize the project (creates .venv and installs dependencies)
uv sync

# Or if starting fresh, initialize with:
uv init --bare (for existing code)

## Quick Start

Run full benchmark suite
python main.py --mode full

Run only benchmarks
python main.py --mode benchmark

Generate visualizations
python main.py --mode visualize

Custom configuration
python main.py --config custom_config.yaml --output-dir my_results

text

## Configuration

Edit `config/config.yaml` to customize:
- Matrix sizes for benchmarking
- Photonic simulator parameters (noise, precision, optical loss)
- AI workload settings (epochs, batch size, learning rate)
- Visualization preferences

## Development

Run tests
pytest tests/

Run with coverage
pytest --cov=src tests/

Format code
black src/ tests/

Type checking
mypy src/

text

## Roadmap

### Phase 1: Core Implementation (Current)
- [x] Basic project structure
- [ ] Complete CPU baseline
- [ ] Implement photonic simulator
- [ ] Basic benchmarking

### Phase 2: Advanced Features
- [ ] Custom PyTorch autograd for photonic backend
- [ ] More realistic photonic models (MZI arrays, WDM)
- [ ] Power consumption estimation
- [ ] C++ extensions for performance

### Phase 3: Visualization & Analysis
- [ ] Interactive Streamlit dashboard
- [ ] Advanced accuracy analysis
- [ ] Pareto frontier optimization
- [ ] Experiment tracking (MLflow)

## References

- [Photonic AI Acceleration Research](https://lightmatter.co/blog/a-new-kind-of-computer/)
- [Integrated Photonic Tensor Processing](https://arxiv.org/abs/...)
- [Matrix Multiplication on Photonic Chips](https://www.nature.com/articles/...)
