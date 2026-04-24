import pytest

import numpy as np

from photon_sim.ml import NoiseInjectionSchedule


pytest.importorskip("torch")


def test_noise_schedule_interpolates():
    s = NoiseInjectionSchedule(start=0.0, end=0.1, epochs=5)
    assert s.sigma(0) == pytest.approx(0.0)
    assert s.sigma(4) == pytest.approx(0.1)
    assert s.sigma(2) == pytest.approx(0.05)


def test_trainer_runs_one_epoch_on_tiny_mnist_slice():
    from photon_sim.ml import HardwareAwareTrainer

    rng = np.random.default_rng(0)
    x = rng.random((64, 784)).astype(np.float32)
    y = rng.integers(0, 10, size=64).astype(np.int64)

    trainer = HardwareAwareTrainer(
        layer_sizes=[784, 32, 10],
        precision_bits=16,
        schedule=NoiseInjectionSchedule(start=0.0, end=0.0, epochs=1),
        batch_size=32,
    )
    report, weights = trainer.fit(x, y, x, y, epochs=1)
    assert report.weights_exported
    assert len(weights) == 2
    # shapes align with layer_sizes
    assert weights[0][0].shape == (784, 32)
    assert weights[0][1].shape == (32,)
    assert weights[1][0].shape == (32, 10)
