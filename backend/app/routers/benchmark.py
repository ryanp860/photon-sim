from fastapi import APIRouter, HTTPException

from photon_sim.benchmark import EnergyModel, SpeedModel
from photon_sim.photonic_sim import PhotonicMatMul

from ..schemas import BenchmarkRequest, BenchmarkResponse, BenchmarkResult


router = APIRouter(prefix="/benchmark", tags=["benchmark"])

_energy = EnergyModel()
_speed = SpeedModel()


@router.post("", response_model=BenchmarkResponse)
async def benchmark(req: BenchmarkRequest) -> BenchmarkResponse:
    results = []
    for size in req.sizes:
        if size < 2 or size > 1024:
            raise HTTPException(status_code=400, detail=f"invalid size {size}")
        sim = PhotonicMatMul(
            noise_stddev=req.noise_stddev,
            precision_bits=req.precision_bits,
        )
        bench = sim.benchmark(size, req.num_trials, warmup=2)
        power = _energy.calculate_power(size, topology=req.topology)
        speed = _speed.calculate_tops_per_watt(
            size, _energy, topology=req.topology
        )
        results.append(
            BenchmarkResult(
                size=size,
                topology=req.topology,
                mean_time_ms=bench["mean_time"] * 1000.0,
                gflops=bench["gflops"],
                total_power_mw=power["total_power_mw"],
                latency_ns=speed["total_latency_ns"],
                tops=speed["tops"],
                tops_per_watt=speed["tops_per_watt"],
                num_mzis=power["num_mzis"],
            )
        )
    return BenchmarkResponse(
        results=results,
        noise_stddev=req.noise_stddev,
        precision_bits=req.precision_bits,
    )
