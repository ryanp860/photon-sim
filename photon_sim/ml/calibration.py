"""
Phase calibration for photonic MZI meshes.

Real photonic chips exhibit per-MZI phase offsets from fabrication variation,
temperature gradients, and aging. Calibration estimates a correction matrix
by comparing the device output to the ideal output on a set of probe vectors,
then fits a linear compensation that minimizes mean-squared residual error.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ..photonic_sim import PhotonicMatMul


@dataclass
class CalibrationReport:
    """Summary of an auto-calibration run."""

    size: int
    num_probes: int
    residual_before: float
    residual_after: float
    condition_number: float
    compensation: np.ndarray = field(repr=False)
    probe_seed: int = 0

    @property
    def improvement_db(self) -> float:
        """Residual error improvement in decibels (higher is better)."""
        if self.residual_after <= 0:
            return float("inf")
        return 10.0 * float(np.log10(self.residual_before / self.residual_after))

    def to_dict(self) -> dict:
        return {
            "size": self.size,
            "num_probes": self.num_probes,
            "residual_before": float(self.residual_before),
            "residual_after": float(self.residual_after),
            "improvement_db": float(self.improvement_db),
            "condition_number": float(self.condition_number),
            "probe_seed": self.probe_seed,
        }


def _residual(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((pred - target) ** 2))


def calibrate_mesh(
    simulator: PhotonicMatMul,
    size: int,
    num_probes: int = 128,
    ridge: float = 1e-4,
    seed: int = 0,
) -> CalibrationReport:
    """
    Fit a linear compensation matrix for a photonic mesh.

    We send random probe vectors through the (noisy) simulator applied to a
    fixed random weight matrix W and compare to the ideal W x. The closed-form
    ridge regression solution gives a compensation matrix C so that
    C @ sim(W x) approximates W x. After calibration we report the in-sample
    residual reduction. This is a standard technique for field calibration of
    analog accelerators and also serves as a regularity check on the simulator.

    Args:
        simulator: The PhotonicMatMul instance to calibrate.
        size: Matrix dimension; the fixed weight is size x size.
        num_probes: Number of random probe inputs.
        ridge: Ridge regularization on the compensation solve.
        seed: RNG seed for reproducibility.
    """
    if size < 2:
        raise ValueError("calibration requires size >= 2")
    if num_probes < size:
        raise ValueError("num_probes must be >= size for a well-posed solve")

    rng = np.random.default_rng(seed)
    W = rng.standard_normal((size, size)).astype(np.float32)
    X = rng.standard_normal((size, num_probes)).astype(np.float32)

    ideal = W @ X                       # [size, num_probes]
    measured = simulator.matmul(W, X)   # [size, num_probes]

    residual_before = _residual(measured, ideal)

    # Solve C measured ~= ideal  ->  C = ideal measured^T (measured measured^T + ridgeI)^-1
    gram = measured @ measured.T
    reg = ridge * np.trace(gram) / size * np.eye(size, dtype=gram.dtype)
    C = ideal @ measured.T @ np.linalg.inv(gram + reg)

    corrected = C @ measured
    residual_after = _residual(corrected, ideal)
    cond = float(np.linalg.cond(gram + reg))

    return CalibrationReport(
        size=size,
        num_probes=num_probes,
        residual_before=residual_before,
        residual_after=residual_after,
        condition_number=cond,
        compensation=C.astype(np.float32),
        probe_seed=seed,
    )


def apply_compensation(
    compensation: np.ndarray, y: np.ndarray
) -> np.ndarray:
    """Apply a previously fitted compensation matrix to simulator output y = sim(W x)."""
    if compensation.shape[1] != y.shape[0]:
        raise ValueError(
            f"compensation shape {compensation.shape} incompatible with output shape {y.shape}"
        )
    return compensation @ y
