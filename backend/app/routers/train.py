from fastapi import APIRouter, HTTPException

from ..schemas import TrainMetric, TrainRequest, TrainResponse
from ..services.mnist_service import get_mnist_service


router = APIRouter(prefix="/train", tags=["train"])


@router.post("/hardware-aware", response_model=TrainResponse)
async def train_hw_aware(req: TrainRequest) -> TrainResponse:
    try:
        from photon_sim.ml import HardwareAwareTrainer, NoiseInjectionSchedule
    except RuntimeError as e:  # pragma: no cover
        raise HTTPException(status_code=503, detail=str(e))

    service = get_mnist_service()
    data = service.ensure_data()

    x_train = data["train_images"][: req.train_samples]
    y_train = data["train_labels"][: req.train_samples]
    x_val = data["test_images"][: req.val_samples]
    y_val = data["test_labels"][: req.val_samples]

    trainer = HardwareAwareTrainer(
        layer_sizes=req.layer_sizes,
        precision_bits=req.precision_bits,
        schedule=NoiseInjectionSchedule(
            start=req.noise_start, end=req.noise_end, epochs=req.epochs
        ),
        lr=req.learning_rate,
        batch_size=req.batch_size,
    )

    report, weights = trainer.fit(
        x_train, y_train, x_val, y_val, epochs=req.epochs
    )
    service.set_hw_aware_weights(weights, req.layer_sizes)

    return TrainResponse(
        layer_sizes=report.layer_sizes,
        precision_bits=report.precision_bits,
        history=[TrainMetric(**m.__dict__) for m in report.history],
        final_val_accuracy=report.final_val_accuracy,
        weights_exported=report.weights_exported,
    )


@router.delete("/hardware-aware")
async def clear() -> dict:
    service = get_mnist_service()
    service.clear_hw_aware_weights()
    return {"status": "cleared"}
