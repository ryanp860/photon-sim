"""
Pareto frontier search across the photonic design space.

Given ranges of noise, precision, topology, and matrix size, sweep the design
space and identify the non-dominated set with respect to (accuracy, TOPS/W).
This is the core "design-space exploration" workflow: it answers the question
"which configurations are not strictly worse than another on every axis?".
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from itertools import product
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from ..photonic_sim import PhotonicMatMul
from ..benchmark import EnergyModel, SpeedModel


@dataclass
class ParetoPoint:
    """A single configuration evaluated during a sweep."""

    noise_stddev: float
    precision_bits: int
    topology: str
    matrix_size: int

    accuracy: float                # 1 - mean relative error (0..1)
    relative_error: float
    mean_abs_error: float
    gflops: float
    tops: float
    tops_per_watt: float
    total_power_mw: float
    latency_ns: float
    num_mzis: int
    is_pareto: bool = False

    def to_dict(self) -> Dict:
        return asdict(self)


def _evaluate_point(
    noise: float,
    precision: int,
    topology: str,
    size: int,
    probe_seed: int,
    energy_model: EnergyModel,
    speed_model: SpeedModel,
) -> ParetoPoint:
    rng = np.random.default_rng(probe_seed)
    sim = PhotonicMatMul(
        noise_stddev=noise,
        precision_bits=precision,
        seed=rng,
    )
    A = rng.standard_normal((size, size)).astype(np.float32)
    B = rng.standard_normal((size, size)).astype(np.float32)

    ideal = A @ B
    measured = sim.matmul(A, B)

    abs_err = np.abs(measured - ideal)
    mean_abs_err = float(np.mean(abs_err))
    rel_err = float(np.mean(abs_err / (np.abs(ideal) + 1e-6)))
    accuracy = max(0.0, 1.0 - rel_err)

    power = energy_model.calculate_power(size, topology=topology)
    speed = speed_model.calculate_tops_per_watt(size, energy_model, topology=topology)

    flops = 2 * size ** 3
    latency_s = speed["total_latency_ns"] * 1e-9
    gflops = flops / latency_s / 1e9 if latency_s > 0 else 0.0

    return ParetoPoint(
        noise_stddev=noise,
        precision_bits=precision,
        topology=topology,
        matrix_size=size,
        accuracy=accuracy,
        relative_error=rel_err,
        mean_abs_error=mean_abs_err,
        gflops=gflops,
        tops=speed["tops"],
        tops_per_watt=speed["tops_per_watt"],
        total_power_mw=power["total_power_mw"],
        latency_ns=speed["total_latency_ns"],
        num_mzis=power["num_mzis"],
    )


def sweep_design_space(
    noise_levels: Sequence[float],
    precision_levels: Sequence[int],
    topologies: Sequence[str] = ("clements", "reck"),
    matrix_sizes: Sequence[int] = (64,),
    probe_seed: int = 0,
    progress_callback: Optional[callable] = None,
) -> List[ParetoPoint]:
    """
    Grid sweep the design space and evaluate every combination.

    Returns the full population (call pareto_frontier afterwards to mark the
    non-dominated set).
    """
    energy = EnergyModel()
    speed = SpeedModel()

    combos = list(product(noise_levels, precision_levels, topologies, matrix_sizes))
    points: List[ParetoPoint] = []

    for idx, (noise, prec, topo, size) in enumerate(combos):
        p = _evaluate_point(noise, prec, topo, size, probe_seed, energy, speed)
        points.append(p)
        if progress_callback is not None:
            progress_callback(idx + 1, len(combos), p)

    return points


def pareto_frontier(
    points: Iterable[ParetoPoint],
    objectives: Sequence[str] = ("accuracy", "tops_per_watt"),
    maximize: Sequence[bool] = (True, True),
) -> List[ParetoPoint]:
    """
    Mark and return the non-dominated subset.

    A point p dominates q if p is >= q on every objective and strictly better
    on at least one. Ties are kept (weakly dominated points remain).
    """
    pts = list(points)
    if not pts:
        return []
    if len(objectives) != len(maximize):
        raise ValueError("objectives and maximize must be the same length")

    def vec(p: ParetoPoint) -> np.ndarray:
        return np.array(
            [getattr(p, k) * (1 if m else -1) for k, m in zip(objectives, maximize)],
            dtype=np.float64,
        )

    vecs = np.stack([vec(p) for p in pts])
    n = len(pts)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        # point j strictly dominates i if vecs[j] >= vecs[i] all, and >  on some
        diffs = vecs - vecs[i]
        dominated_by = np.all(diffs >= 0, axis=1) & np.any(diffs > 1e-12, axis=1)
        if np.any(dominated_by):
            is_pareto[i] = False

    frontier: List[ParetoPoint] = []
    for p, keep in zip(pts, is_pareto):
        p.is_pareto = bool(keep)
        if keep:
            frontier.append(p)

    # sort frontier by first objective ascending for easier plotting
    frontier.sort(key=lambda p: getattr(p, objectives[0]))
    return frontier
