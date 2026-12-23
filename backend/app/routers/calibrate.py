from fastapi import APIRouter

from photon_sim.ml import calibrate_mesh
from photon_sim.photonic_sim import PhotonicMatMul

from ..schemas import CalibrationRequest, CalibrationResponse


router = APIRouter(prefix="/calibrate", tags=["calibrate"])


@router.post("", response_model=CalibrationResponse)
async def calibrate(req: CalibrationRequest) -> CalibrationResponse:
    sim = PhotonicMatMul(
        noise_stddev=req.noise_stddev,
        precision_bits=req.precision_bits,
        seed=[req.seed, 1],  # its own stream, so the noise is independent of the probes
    )
    report = calibrate_mesh(
        simulator=sim,
        size=req.matrix_size,
        num_probes=req.num_probes,
        ridge=req.ridge,
        seed=req.seed,
    )
    return CalibrationResponse(**report.to_dict())
