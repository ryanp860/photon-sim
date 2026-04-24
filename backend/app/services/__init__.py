"""Service layer: owns long-lived state (MNIST cache, trained weights, calibration)."""

from .simulator_service import run_simulation
from .mnist_service import MnistService, get_mnist_service
from .mesh_service import build_mesh_graph

__all__ = ["run_simulation", "MnistService", "get_mnist_service", "build_mesh_graph"]
