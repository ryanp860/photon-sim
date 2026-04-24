from fastapi import APIRouter, HTTPException

from ..schemas import SimulateRequest, SimulateResponse
from ..services.simulator_service import run_simulation


router = APIRouter(prefix="/simulate", tags=["simulate"])


@router.post("", response_model=SimulateResponse)
async def simulate(req: SimulateRequest) -> SimulateResponse:
    try:
        return run_simulation(req)
    except Exception as e:  # pragma: no cover - surface to client
        raise HTTPException(status_code=500, detail=str(e))
