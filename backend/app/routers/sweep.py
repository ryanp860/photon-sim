from fastapi import APIRouter, HTTPException
from pydantic import ValidationError

from ..schemas import SimulateRequest, SweepPoint, SweepRequest, SweepResponse
from ..services.simulator_service import run_simulation


router = APIRouter(prefix="/sweep", tags=["sweep"])


def _with_override(base: SimulateRequest, variable: str, value: float) -> SimulateRequest:
    kwargs = base.model_dump()
    if variable == "noise":
        kwargs["noise_stddev"] = float(value)
    elif variable == "precision":
        kwargs["precision_bits"] = int(round(value))
    elif variable == "matrix_size":
        kwargs["matrix_size"] = int(round(value))
    elif variable == "optical_loss":
        kwargs["optical_loss"] = float(value)
    else:
        raise HTTPException(status_code=400, detail=f"unknown sweep variable {variable}")
    try:
        return SimulateRequest(**kwargs)
    except ValidationError as e:
        raise HTTPException(
            status_code=422, detail=e.errors(include_url=False, include_context=False)
        )


@router.post("", response_model=SweepResponse)
async def sweep(req: SweepRequest) -> SweepResponse:
    points = []
    for v in req.axis.values:
        sim_req = _with_override(req.baseline, req.axis.variable, v)
        res = run_simulation(sim_req)
        acc = max(0.0, 1.0 - res.relative_error)
        points.append(
            SweepPoint(
                variable_value=float(v),
                accuracy=acc,
                relative_error=res.relative_error,
                mean_abs_error=res.mean_absolute_error,
                gflops=res.gflops,
                tops=res.tops,
                tops_per_watt=res.tops_per_watt,
                total_power_mw=res.total_power_mw,
                latency_ns=res.latency_ns,
            )
        )
    return SweepResponse(
        variable=req.axis.variable,
        points=points,
        baseline=req.baseline,
    )
