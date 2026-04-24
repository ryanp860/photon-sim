"""
Photon-Sim ML toolkit: hardware-aware training, calibration, Pareto search,
and device presets for exploring photonic accelerator design space.
"""

from .presets import DEVICE_PRESETS, DevicePreset, get_preset, list_presets
from .calibration import CalibrationReport, calibrate_mesh
from .pareto import ParetoPoint, sweep_design_space, pareto_frontier
from .hardware_aware import HardwareAwareTrainer, NoiseInjectionSchedule

__all__ = [
    "DEVICE_PRESETS",
    "DevicePreset",
    "get_preset",
    "list_presets",
    "CalibrationReport",
    "calibrate_mesh",
    "ParetoPoint",
    "sweep_design_space",
    "pareto_frontier",
    "HardwareAwareTrainer",
    "NoiseInjectionSchedule",
]
