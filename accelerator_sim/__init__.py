# Accelerator Sim Package
"""
Photonic AI Accelerator Simulator

A high-fidelity simulator for photonic computing and AI acceleration.
"""

from .photonic_sim import PhotonicMatMul
from .baseline_cpu import CPUMatMul
from .engine import (
    PhotonicLinearLayer,
    SimpleMLP,
    PhotonicInferenceEngine,
    MNISTDataLoader,
    create_mnist_inference_engine
)

__version__ = "0.1.0"
__all__ = [
    "PhotonicMatMul",
    "CPUMatMul",
    "PhotonicLinearLayer",
    "SimpleMLP",
    "PhotonicInferenceEngine",
    "MNISTDataLoader",
    "create_mnist_inference_engine"
]
