from typing import Optional

import numpy as np
from fastapi import APIRouter, HTTPException, Query

from ..schemas import (
    MnistEvaluateRequest,
    MnistEvaluateResponse,
    MnistInferenceRequest,
    MnistInferenceResponse,
    MnistSampleResponse,
)
from ..services.mnist_service import get_mnist_service


router = APIRouter(prefix="/mnist", tags=["mnist"])


@router.get("/sample", response_model=MnistSampleResponse)
async def sample(index: Optional[int] = Query(default=None, ge=0)) -> MnistSampleResponse:
    service = get_mnist_service()
    try:
        idx, label, pixels = service.sample(index)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"MNIST unavailable: {e}")
    return MnistSampleResponse(
        index=idx, label=label, pixels=pixels.astype(float).tolist()
    )


@router.post("/infer", response_model=MnistInferenceResponse)
async def infer(req: MnistInferenceRequest) -> MnistInferenceResponse:
    service = get_mnist_service()
    pixels = np.array(req.pixels, dtype=np.float32)
    if pixels.shape != (784,):
        raise HTTPException(status_code=400, detail="pixels must be length 784")
    result = service.infer_digit(
        pixels=pixels,
        noise_stddev=req.noise_stddev,
        precision_bits=req.precision_bits,
        use_hardware_aware=req.use_hardware_aware_weights,
    )
    return MnistInferenceResponse(**result)


@router.post("/evaluate", response_model=MnistEvaluateResponse)
async def evaluate(req: MnistEvaluateRequest) -> MnistEvaluateResponse:
    service = get_mnist_service()
    try:
        result = service.evaluate(
            num_samples=req.num_samples,
            noise_stddev=req.noise_stddev,
            precision_bits=req.precision_bits,
            use_hardware_aware=req.use_hardware_aware_weights,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return MnistEvaluateResponse(**result)
