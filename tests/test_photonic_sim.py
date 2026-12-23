"""
Tests for photonic simulator.
"""

import pytest
import numpy as np
from photon_sim.photonic_sim import PhotonicMatMul
from photon_sim.baseline_cpu import CPUMatMul


def test_photonic_matmul_shape():
    """Test that output shape is correct."""
    photonic = PhotonicMatMul()
    
    A = np.random.randn(100, 50)
    B = np.random.randn(50, 80)
    C = photonic.matmul(A, B)
    
    assert C.shape == (100, 80)


def test_photonic_noise_effect():
    """Test that noise affects results."""
    photonic_noisy = PhotonicMatMul(noise_stddev=0.1)
    photonic_clean = PhotonicMatMul(noise_stddev=0.0)
    
    A = np.random.randn(50, 50)
    B = np.random.randn(50, 50)
    
    C_noisy = photonic_noisy.matmul(A, B)
    C_clean = photonic_clean.matmul(A, B)
    
    # Results should differ due to noise
    assert not np.allclose(C_noisy, C_clean)


def test_photonic_vs_cpu_accuracy():
    """Test accuracy compared to CPU baseline (using lossless photonic)."""
    cpu = CPUMatMul()
    # Use lossless photonic for fair accuracy comparison
    photonic = PhotonicMatMul(noise_stddev=0.01, optical_loss=0.0, coupling_loss=0.0)
    
    A = np.random.randn(100, 100).astype(np.float32)
    B = np.random.randn(100, 100).astype(np.float32)
    
    C_cpu = cpu.matmul(A, B)
    C_photonic = photonic.matmul(A, B)
    
    relative_error = np.mean(np.abs(C_cpu - C_photonic) / (np.abs(C_cpu) + 1e-8))
    
    # Error should be reasonably small (noise only)
    assert relative_error < 0.15, f"Relative error {relative_error:.4f} exceeds threshold"


# TODO: Add more tests
# - Test FFT vs non-FFT modes
# - Test different precision bits
# - Test optical loss effects


@pytest.mark.parametrize("topology", ["clements", "reck"])
@pytest.mark.parametrize("n", range(2, 9))
def test_decomposition_rebuilds_the_unitary(n, topology):
    """Decomposing a random unitary and rebuilding it must give the same matrix back."""
    rng = np.random.default_rng(n)
    U, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    sim = PhotonicMatMul()
    decomposition = sim.decompose_unitary(U, topology)
    assert decomposition["num_mzis"] == n * (n - 1) // 2
    assert np.allclose(sim.reconstruct_unitary(decomposition), U, atol=1e-10)
