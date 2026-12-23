"""
Train the MNIST weights the demo ships with.

    python -m photon_sim.train_demo
"""

from pathlib import Path

import numpy as np
import torch

from .engine import MNIST_WEIGHTS, MNISTDataLoader
from .ml import HardwareAwareTrainer, NoiseInjectionSchedule

SEED = 0
EPOCHS = 5


def main() -> None:
    np.random.seed(SEED)  # forward-pass noise
    torch.manual_seed(SEED)  # initial weights and batch order

    data = MNISTDataLoader(str(Path(__file__).parents[1] / "data" / "mnist")).load()
    trainer = HardwareAwareTrainer(
        layer_sizes=[784, 256, 128, 10],
        precision_bits=8,
        schedule=NoiseInjectionSchedule(start=0.0, end=0.02, epochs=EPOCHS),
    )
    x_train, y_train, x_test, y_test = (
        data[k] for k in ("train_images", "train_labels", "test_images", "test_labels")
    )
    report, weights = trainer.fit(x_train, y_train, x_test, y_test, epochs=EPOCHS)
    arrays = {}
    for i, (w, b) in enumerate(weights):
        # float16 halves the file
        arrays[f"w{i}"], arrays[f"b{i}"] = w.astype(np.float16), b.astype(np.float16)
    np.savez_compressed(MNIST_WEIGHTS, **arrays)
    print(f"val accuracy {report.final_val_accuracy:.4f}, wrote {MNIST_WEIGHTS}")


if __name__ == "__main__":
    main()
