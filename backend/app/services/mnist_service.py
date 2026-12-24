"""
MNIST service: holds cached MNIST data, the shipped pretrained model,
and optionally a hardware-aware trained model. All access should go through
get_mnist_service() which returns a singleton.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from photon_sim.engine import (
    MNIST_WEIGHTS,
    MNISTDataLoader,
    PhotonicInferenceEngine,
    SimpleMLP,
    create_pretrained_mnist_weights,
    load_weights,
    save_weights,
)
from photon_sim.photonic_sim import PhotonicMatMul


DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "mnist"
# What the Training page last produced; gitignored
TRAINED_WEIGHTS = MNIST_WEIGHTS.with_name("mnist_weights_trained.npz")


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    """Total variation distance between two distributions: 0 when equal, 1 when disjoint."""
    return float(0.5 * np.sum(np.abs(p - q)))


class MnistService:
    """Holds MNIST test data and a shared inference engine."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: Optional[Dict[str, np.ndarray]] = None
        self._default_weights: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
        self._hw_aware_weights: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
        self._layer_sizes: List[int] = [784, 256, 128, 10]
        if TRAINED_WEIGHTS.exists():
            self._restore_trained()

    def _restore_trained(self) -> None:
        try:
            weights = load_weights(TRAINED_WEIGHTS)
            sizes = [weights[0][0].shape[0]] + [b.shape[0] for _, b in weights]
            if (sizes[0], sizes[-1]) != (784, 10):
                raise ValueError(f"layer sizes {sizes} are not 784 in, 10 out")
            SimpleMLP(sizes).load_pretrained_weights(weights)  # raises if layers do not fit
        except Exception as e:  # a bad file must not take the API down
            logging.getLogger(__name__).warning("ignoring %s: %s", TRAINED_WEIGHTS, e)
            return
        self._hw_aware_weights, self._layer_sizes = weights, sizes

    # ----- data ---------------------------------------------------------

    def ensure_data(self) -> Dict[str, np.ndarray]:
        if self._data is None:
            with self._lock:
                if self._data is None:
                    loader = MNISTDataLoader(data_dir=str(DATA_DIR))
                    self._data = loader.load()
        return self._data

    def sample(self, index: Optional[int] = None) -> Tuple[int, int, np.ndarray]:
        data = self.ensure_data()
        images = data["test_images"]
        labels = data["test_labels"]
        if index is None:
            idx = int(np.random.randint(0, len(images)))
        else:
            idx = int(index) % len(images)
        return idx, int(labels[idx]), images[idx].astype(np.float32)

    # ----- weights ------------------------------------------------------

    def default_weights(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        if self._default_weights is None:
            self._default_weights = create_pretrained_mnist_weights()
        return self._default_weights

    def set_hw_aware_weights(
        self, weights: List[Tuple[np.ndarray, np.ndarray]], layer_sizes: List[int]
    ) -> None:
        with self._lock:
            self._hw_aware_weights = weights
            self._layer_sizes = list(layer_sizes)
            save_weights(TRAINED_WEIGHTS, weights)

    def hw_aware_layer_sizes(self) -> Optional[List[int]]:
        return self._layer_sizes if self.has_hw_aware_weights() else None

    def has_hw_aware_weights(self) -> bool:
        return self._hw_aware_weights is not None

    def clear_hw_aware_weights(self) -> None:
        with self._lock:
            self._hw_aware_weights = None
            self._layer_sizes = [784, 256, 128, 10]
            TRAINED_WEIGHTS.unlink(missing_ok=True)

    # ----- inference ----------------------------------------------------

    def _build_engine(
        self,
        noise_stddev: float,
        precision_bits: int,
        use_hardware_aware: bool,
    ) -> PhotonicInferenceEngine:
        if use_hardware_aware and self._hw_aware_weights is not None:
            layer_sizes = self._layer_sizes
            weights = self._hw_aware_weights
        else:
            layer_sizes = [784, 256, 128, 10]
            weights = self.default_weights()

        model = SimpleMLP(
            layer_sizes=layer_sizes,
            simulator_config={
                "noise_stddev": noise_stddev,
                "precision_bits": precision_bits,
            },
        )
        model.load_pretrained_weights(weights)
        return PhotonicInferenceEngine(model)

    def _cpu_predict(
        self, pixels: np.ndarray, use_hardware_aware: bool
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Noise-free reference using the same weights."""
        if use_hardware_aware and self._hw_aware_weights is not None:
            weights = self._hw_aware_weights
        else:
            weights = self.default_weights()

        x = pixels.reshape(1, -1).astype(np.float32)
        for i, (w, b) in enumerate(weights):
            x = x @ w + b
            is_last = i == len(weights) - 1
            if not is_last:
                x = np.maximum(x, 0.0)
        logits = x
        e = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        probs = e / np.sum(e, axis=-1, keepdims=True)
        return probs[0], logits[0]

    def infer_digit(
        self,
        pixels: np.ndarray,
        noise_stddev: float,
        precision_bits: int,
        use_hardware_aware: bool,
    ) -> Dict:
        engine = self._build_engine(noise_stddev, precision_bits, use_hardware_aware)

        start = time.perf_counter()
        photonic_probs = engine.model.predict_proba(pixels.reshape(1, -1))[0]
        photonic_ms = (time.perf_counter() - start) * 1000.0

        start = time.perf_counter()
        cpu_probs, _ = self._cpu_predict(pixels, use_hardware_aware)
        cpu_ms = (time.perf_counter() - start) * 1000.0

        top_k_idx = np.argsort(photonic_probs)[-3:][::-1]
        top_k = [
            {"digit": int(i), "probability": float(photonic_probs[i])}
            for i in top_k_idx
        ]

        return {
            "predicted_digit": int(np.argmax(photonic_probs)),
            "cpu_predicted_digit": int(np.argmax(cpu_probs)),
            "probabilities": photonic_probs.astype(float).tolist(),
            "cpu_probabilities": cpu_probs.astype(float).tolist(),
            "top_k": top_k,
            "simulation_time_ms": photonic_ms,
            "cpu_latency_ms": cpu_ms,
            "total_variation": total_variation(photonic_probs, cpu_probs),
        }

    def evaluate(
        self,
        num_samples: int,
        noise_stddev: float,
        precision_bits: int,
        use_hardware_aware: bool,
    ) -> Dict:
        data = self.ensure_data()
        images = data["test_images"][:num_samples]
        labels = data["test_labels"][:num_samples]

        engine = self._build_engine(noise_stddev, precision_bits, use_hardware_aware)

        start = time.perf_counter()
        preds = engine.run_inference(images, batch_size=64)
        elapsed = time.perf_counter() - start

        acc = float(np.mean(preds == labels))
        samples_per_second = num_samples / elapsed if elapsed > 0 else 0.0

        # CPU reference
        cpu_correct = 0
        for i in range(num_samples):
            p, _ = self._cpu_predict(images[i], use_hardware_aware)
            if int(np.argmax(p)) == int(labels[i]):
                cpu_correct += 1
        cpu_acc = cpu_correct / num_samples

        per_class: Dict[str, float] = {}
        for c in range(10):
            mask = labels == c
            if int(np.sum(mask)) > 0:
                per_class[str(c)] = float(np.mean(preds[mask] == c))

        conf = np.zeros((10, 10), dtype=int)
        for t, p in zip(labels, preds):
            conf[int(t), int(p)] += 1

        return {
            "accuracy": acc,
            "cpu_accuracy": cpu_acc,
            "inference_time_s": elapsed,
            "samples_per_second": samples_per_second,
            "per_class_accuracy": per_class,
            "confusion_matrix": conf.tolist(),
        }


_service: Optional[MnistService] = None


def get_mnist_service() -> MnistService:
    global _service
    if _service is None:
        _service = MnistService()
    return _service
