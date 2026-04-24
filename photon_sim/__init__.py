"""
Photon-Sim
==========

High-fidelity photonic AI accelerator simulator with hardware-aware training,
auto-calibration, and Pareto design-space exploration.
"""

from .photonic_sim import PhotonicMatMul
from .baseline_cpu import CPUMatMul
from .benchmark import Benchmark, EnergyModel, SpeedModel
from .engine import (
    PhotonicLinearLayer,
    SimpleMLP,
    PhotonicInferenceEngine,
    MNISTDataLoader,
    create_mnist_inference_engine,
    create_pretrained_mnist_weights,
)
from . import ml

__version__ = "0.2.0"
__all__ = [
    "PhotonicMatMul",
    "CPUMatMul",
    "Benchmark",
    "EnergyModel",
    "SpeedModel",
    "PhotonicLinearLayer",
    "SimpleMLP",
    "PhotonicInferenceEngine",
    "MNISTDataLoader",
    "create_mnist_inference_engine",
    "create_pretrained_mnist_weights",
    "ml",
]
