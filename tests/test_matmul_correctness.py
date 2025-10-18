"""
Comprehensive matrix multiplication correctness tests.
"""

import pytest
import numpy as np
from src.baseline_cpu import CPUMatMul
from src.photonic_sim import PhotonicMatMul


@pytest.fixture
def backends():
    """Fixture providing all backends."""
    return {
        "cpu": CPUMatMul(),
        "photonic_clean": PhotonicMatMul(noise_stddev=0.0, optical_loss=0.0),
        "photonic_noisy": PhotonicMatMul(noise_stddev=0.01, optical_loss=0.05)
    }


def test_identity_matrix(backends):
    """Test multiplication with identity matrix."""
    A = np.random.randn(50, 50)
    I = np.eye(50)
    
    for name, backend in backends.items():
        result = backend.matmul(A, I)
        np.testing.assert_array_almost_equal(result, A, decimal=2,
                                            err_msg=f"Failed for {name}")


def test_zero_matrix(backends):
    """Test multiplication with zero matrix."""
    A = np.random.randn(50, 50)
    Z = np.zeros((50, 50))
    
    for name, backend in backends.items():
        result = backend.matmul(A, Z)
        np.testing.assert_array_almost_equal(result, Z, decimal=2,
                                            err_msg=f"Failed for {name}")


# TODO: Add more correctness tests
# - Associativity tests
# - Commutativity tests (where applicable)
# - Distributivity tests
