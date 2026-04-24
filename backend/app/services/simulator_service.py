"""Stateless helpers for running a single photonic simulation."""

from __future__ import annotations

import time
from typing import Dict

import numpy as np

from photon_sim.benchmark import EnergyModel, SpeedModel
from photon_sim.photonic_sim import PhotonicMatMul

from ..schemas import SimulateRequest, SimulateResponse


_energy_model = EnergyModel()
_speed_model = SpeedModel()


def _snr_db(signal: np.ndarray, noise: np.ndarray) -> float:
    signal_power = float(np.mean(signal ** 2))
    noise_power = float(np.mean(noise ** 2))
    if noise_power <= 0:
        return float("inf")
    if signal_power <= 0:
        return float("-inf")
    return 10.0 * float(np.log10(signal_power / noise_power))


def run_simulation(req: SimulateRequest) -> SimulateResponse:
    sim = PhotonicMatMul(
        noise_stddev=req.noise_stddev,
        precision_bits=req.precision_bits,
        optical_loss=req.optical_loss,
        coupling_loss=req.coupling_loss,
        enable_wdm=req.enable_wdm,
        num_wdm_channels=req.num_wdm_channels,
        thermal_phase_shift_stddev=req.thermal_phase_shift_stddev,
    )

    rng = np.random.default_rng(req.seed)
    A = rng.standard_normal((req.matrix_size, req.matrix_size)).astype(np.float32)
    B = rng.standard_normal((req.matrix_size, req.matrix_size)).astype(np.float32)

    ideal = A @ B
    start = time.perf_counter()
    measured = sim.matmul(A, B)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    abs_err = np.abs(measured - ideal)
    mean_abs_err = float(np.mean(abs_err))
    max_abs_err = float(np.max(abs_err))
    rel_err = float(np.mean(abs_err / (np.abs(ideal) + 1e-6)))
    fro_err = float(np.linalg.norm(abs_err, ord="fro"))
    snr = _snr_db(ideal, measured - ideal)

    flops = 2 * req.matrix_size ** 3
    gflops = flops / (elapsed_ms / 1000.0) / 1e9 if elapsed_ms > 0 else 0.0

    power = _energy_model.calculate_power(req.matrix_size, topology=req.topology)
    speed = _speed_model.calculate_tops_per_watt(
        req.matrix_size, _energy_model, topology=req.topology
    )
    energy = _energy_model.calculate_energy_per_op(
        req.matrix_size, speed["total_latency_ns"], topology=req.topology
    )

    return SimulateResponse(
        matrix_size=req.matrix_size,
        topology=req.topology,
        noise_stddev=req.noise_stddev,
        precision_bits=req.precision_bits,
        mean_output_value=float(np.mean(measured)),
        std_output_value=float(np.std(measured)),
        max_output_value=float(np.max(measured)),
        min_output_value=float(np.min(measured)),
        mean_absolute_error=mean_abs_err,
        max_absolute_error=max_abs_err,
        relative_error=rel_err,
        frobenius_error=fro_err,
        snr_db=snr,
        gflops=gflops,
        computation_time_ms=elapsed_ms,
        power_breakdown={
            k: float(v)
            for k, v in power.items()
            if k.endswith("_mw") or k.endswith("_w")
        },
        total_power_mw=float(power["total_power_mw"]),
        num_mzis=int(power["num_mzis"]),
        latency_breakdown={
            k: float(v) for k, v in speed.items() if k.endswith("_ns")
        },
        latency_ns=float(speed["total_latency_ns"]),
        tops=float(speed["tops"]),
        tops_per_watt=float(speed["tops_per_watt"]),
        energy_per_op_pj=float(energy["energy_per_flop_pj"]),
    )


def evaluate_matmul(
    noise_stddev: float,
    precision_bits: int,
    matrix_size: int,
    topology: str,
    seed: int = 0,
) -> Dict[str, float]:
    """Return accuracy/throughput metrics for a single configuration."""
    req = SimulateRequest(
        matrix_size=matrix_size,
        noise_stddev=noise_stddev,
        precision_bits=precision_bits,
        topology=topology,
        seed=seed,
    )
    res = run_simulation(req)
    return {
        "accuracy": max(0.0, 1.0 - res.relative_error),
        "relative_error": res.relative_error,
        "mean_abs_error": res.mean_absolute_error,
        "gflops": res.gflops,
        "tops": res.tops,
        "tops_per_watt": res.tops_per_watt,
        "total_power_mw": res.total_power_mw,
        "latency_ns": res.latency_ns,
    }
