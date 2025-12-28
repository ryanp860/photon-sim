"""
Comprehensive matrix multiplication correctness tests.
"""

import pytest
import numpy as np
from accelerator_sim.photonic_sim import PhotonicMatMul
from accelerator_sim.baseline_cpu import CPUMatMul


@pytest.fixture
def backends():
    """Fixture providing all backends."""
    return {
        "cpu": CPUMatMul(),
        "photonic_clean": PhotonicMatMul(noise_stddev=0.0, optical_loss=0.0, coupling_loss=0.0),
        "photonic_noisy": PhotonicMatMul(noise_stddev=0.01, optical_loss=0.05)
    }


@pytest.fixture
def lossless_backends():
    """Fixture providing only lossless backends for correctness tests."""
    return {
        "cpu": CPUMatMul(),
        "photonic_clean": PhotonicMatMul(
            noise_stddev=0.0, 
            optical_loss=0.0, 
            coupling_loss=0.0,
            enable_shot_noise=False
        )
    }


def test_identity_matrix(lossless_backends):
    """Test multiplication with identity matrix (lossless backends only)."""
    A = np.random.randn(50, 50).astype(np.float32)
    I = np.eye(50, dtype=np.float32)
    
    for name, backend in lossless_backends.items():
        result = backend.matmul(A, I)
        np.testing.assert_array_almost_equal(result, A, decimal=2,
                                            err_msg=f"Failed for {name}")


def test_zero_matrix(lossless_backends):
    """Test multiplication with zero matrix (lossless backends only)."""
    A = np.random.randn(50, 50).astype(np.float32)
    Z = np.zeros((50, 50), dtype=np.float32)
    
    for name, backend in lossless_backends.items():
        result = backend.matmul(A, Z)
        np.testing.assert_array_almost_equal(result, Z, decimal=2,
                                            err_msg=f"Failed for {name}")


def test_lossy_backend_attenuation(backends):
    """Test that lossy photonic backend attenuates signals as expected."""
    A = np.ones((50, 50), dtype=np.float32)
    B = np.ones((50, 50), dtype=np.float32)
    
    cpu_result = backends["cpu"].matmul(A, B)
    photonic_result = backends["photonic_noisy"].matmul(A, B)
    
    # Photonic result should be smaller due to optical loss
    assert np.mean(photonic_result) < np.mean(cpu_result), \
        "Lossy photonic backend should attenuate signals"


# TODO: Add more correctness tests
# - Associativity tests
# - Commutativity tests (where applicable)
# - Distributivity tests
