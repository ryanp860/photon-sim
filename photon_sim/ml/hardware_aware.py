"""
Hardware-aware training for photonic neural networks.

The classic failure mode of photonic inference is that a model trained on
ideal (noise-free) matmuls degrades sharply when deployed to a noisy analog
device. Hardware-aware training closes this gap by injecting simulator noise
and quantization into the forward pass during training while routing clean
gradients backward via a straight-through estimator (STE).

This module implements:
  - NoiseInjectionSchedule: curriculum that ramps noise during training.
  - HardwareAwarePhotonicLayer: torch.nn.Module wrapping PhotonicMatMul in a
    STE so gradients flow through an ideal matmul.
  - HardwareAwareTrainer: convenience loop for MNIST that exports trained
    weights back to the numpy-based PhotonicInferenceEngine.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    _HAS_TORCH = True
except ImportError:  # pragma: no cover - torch is a declared dependency
    _HAS_TORCH = False

from ..photonic_sim import PhotonicMatMul


@dataclass
class NoiseInjectionSchedule:
    """Linear noise curriculum: anneal sigma from start -> end over `epochs`."""

    start: float = 0.0
    end: float = 0.03
    epochs: int = 10

    def sigma(self, epoch: int) -> float:
        if self.epochs <= 1:
            return self.end
        t = min(max(epoch / (self.epochs - 1), 0.0), 1.0)
        return float(self.start + (self.end - self.start) * t)


if _HAS_TORCH:

    class _PhotonicSTE(torch.autograd.Function):
        """Forward simulates photonic matmul; backward uses ideal gradients."""

        @staticmethod
        def forward(ctx, x: torch.Tensor, w: torch.Tensor, sigma: float, precision_bits: int):
            ctx.save_for_backward(x, w)
            x_np = x.detach().cpu().numpy().astype(np.float32)
            w_np = w.detach().cpu().numpy().astype(np.float32)
            sim = PhotonicMatMul(
                noise_stddev=float(sigma),
                precision_bits=int(precision_bits),
                enable_shot_noise=False,
            )
            y = sim.matmul(x_np, w_np)
            return torch.from_numpy(y.astype(np.float32)).to(x.device)

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            x, w = ctx.saved_tensors
            grad_x = grad_output @ w.t()
            grad_w = x.t() @ grad_output
            return grad_x, grad_w, None, None


    class HardwareAwarePhotonicLayer(nn.Module):
        """Linear layer whose forward pass uses the photonic simulator."""

        def __init__(
            self,
            in_features: int,
            out_features: int,
            precision_bits: int = 8,
            bias: bool = True,
        ):
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            self.precision_bits = precision_bits
            scale = (2.0 / (in_features + out_features)) ** 0.5
            self.weight = nn.Parameter(torch.randn(in_features, out_features) * scale)
            self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
            self._sigma = 0.0

        def set_noise(self, sigma: float) -> None:
            self._sigma = float(sigma)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            y = _PhotonicSTE.apply(x, self.weight, self._sigma, self.precision_bits)
            if self.bias is not None:
                y = y + self.bias
            return y


    class HardwareAwareMLP(nn.Module):
        def __init__(self, layer_sizes: List[int], precision_bits: int = 8):
            super().__init__()
            layers: List[nn.Module] = []
            for i in range(len(layer_sizes) - 1):
                layers.append(
                    HardwareAwarePhotonicLayer(
                        layer_sizes[i], layer_sizes[i + 1],
                        precision_bits=precision_bits,
                    )
                )
                if i < len(layer_sizes) - 2:
                    layers.append(nn.ReLU())
            self.net = nn.Sequential(*layers)
            self.layer_sizes = layer_sizes

        def set_noise(self, sigma: float) -> None:
            for m in self.modules():
                if isinstance(m, HardwareAwarePhotonicLayer):
                    m.set_noise(sigma)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)


@dataclass
class TrainingMetric:
    epoch: int
    train_loss: float
    val_accuracy: float
    sigma: float


@dataclass
class TrainingReport:
    layer_sizes: List[int]
    precision_bits: int
    history: List[TrainingMetric] = field(default_factory=list)
    final_val_accuracy: float = 0.0
    weights_exported: bool = False

    def to_dict(self) -> Dict:
        return {
            "layer_sizes": self.layer_sizes,
            "precision_bits": self.precision_bits,
            "final_val_accuracy": self.final_val_accuracy,
            "weights_exported": self.weights_exported,
            "history": [m.__dict__ for m in self.history],
        }


class HardwareAwareTrainer:
    """
    Train a small MLP with photonic noise injection and export weights.

    Typical usage:
        trainer = HardwareAwareTrainer(layer_sizes=[784, 128, 10], precision_bits=8)
        report, weights = trainer.fit(x_train, y_train, x_val, y_val, epochs=5)
        engine.model.load_pretrained_weights(weights)
    """

    def __init__(
        self,
        layer_sizes: List[int] = (784, 128, 10),
        precision_bits: int = 8,
        schedule: Optional[NoiseInjectionSchedule] = None,
        lr: float = 1e-3,
        batch_size: int = 128,
        device: str = "cpu",
    ):
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for HardwareAwareTrainer")
        self.layer_sizes = list(layer_sizes)
        self.precision_bits = precision_bits
        self.schedule = schedule or NoiseInjectionSchedule()
        self.lr = lr
        self.batch_size = batch_size
        self.device = torch.device(device)

    def _build_model(self) -> "HardwareAwareMLP":
        return HardwareAwareMLP(self.layer_sizes, self.precision_bits).to(self.device)

    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 5,
        progress_callback: Optional[Callable[[TrainingMetric], None]] = None,
    ) -> Tuple[TrainingReport, List[Tuple[np.ndarray, np.ndarray]]]:
        model = self._build_model()
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)
        loss_fn = nn.CrossEntropyLoss()

        x_tr = torch.from_numpy(x_train.astype(np.float32)).to(self.device)
        y_tr = torch.from_numpy(y_train.astype(np.int64)).to(self.device)
        x_va = torch.from_numpy(x_val.astype(np.float32)).to(self.device)
        y_va = torch.from_numpy(y_val.astype(np.int64)).to(self.device)

        loader = DataLoader(
            TensorDataset(x_tr, y_tr),
            batch_size=self.batch_size,
            shuffle=True,
        )

        report = TrainingReport(
            layer_sizes=self.layer_sizes, precision_bits=self.precision_bits
        )

        for epoch in range(epochs):
            sigma = self.schedule.sigma(epoch) if epochs > 1 else self.schedule.end
            model.set_noise(sigma)

            model.train()
            total_loss = 0.0
            n = 0
            for xb, yb in loader:
                opt.zero_grad()
                logits = model(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                opt.step()
                total_loss += loss.item() * xb.size(0)
                n += xb.size(0)
            train_loss = total_loss / max(n, 1)

            model.eval()
            with torch.no_grad():
                model.set_noise(self.schedule.end)  # evaluate at deploy noise
                preds = model(x_va).argmax(dim=1)
                val_acc = float((preds == y_va).float().mean().item())

            m = TrainingMetric(
                epoch=epoch, train_loss=train_loss, val_accuracy=val_acc, sigma=sigma
            )
            report.history.append(m)
            if progress_callback is not None:
                progress_callback(m)

        report.final_val_accuracy = report.history[-1].val_accuracy if report.history else 0.0
        weights = self._export_weights(model)
        report.weights_exported = True
        return report, weights

    @staticmethod
    def _export_weights(model: "HardwareAwareMLP") -> List[Tuple[np.ndarray, np.ndarray]]:
        exported: List[Tuple[np.ndarray, np.ndarray]] = []
        for m in model.modules():
            if isinstance(m, HardwareAwarePhotonicLayer):
                w = m.weight.detach().cpu().numpy().astype(np.float32)
                b = (
                    m.bias.detach().cpu().numpy().astype(np.float32)
                    if m.bias is not None
                    else np.zeros(m.out_features, dtype=np.float32)
                )
                exported.append((w, b))
        return exported
