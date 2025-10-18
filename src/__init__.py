"""
Photonic AI Accelerator Simulator
==================================

A Python framework for comparing CPU and photonic-inspired AI acceleration.
"""

__version__ = "0.1.0"
__author__ = "Your Name"

from .baseline_cpu import CPUMatMul
from .photonic_sim import PhotonicMatMul
from .ai_workload import MNISTClassifier

__all__ = ["CPUMatMul", "PhotonicMatMul", "MNISTClassifier"]
