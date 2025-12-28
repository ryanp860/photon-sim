"""
Tests for CPU baseline matrix multiplication.
"""

import pytest
import numpy as np
from accelerator_sim.baseline_cpu import CPUMatMul


def test_cpu_matmul_shape():
    """Test that output shape is correct."""
    cpu = CPUMatMul()
    
    A = np.random.randn(100, 50)
    B = np.random.randn(50, 80)
    C = cpu.matmul(A, B)
    
    assert C.shape == (100, 80)


def test_cpu_matmul_correctness():
    """Test that matmul produces correct results."""
    cpu = CPUMatMul()
    
    A = np.array([[1, 2], [3, 4]])
    B = np.array([[5, 6], [7, 8]])
    C = cpu.matmul(A, B)
    
    expected = np.array([[19, 22], [43, 50]])
    np.testing.assert_array_almost_equal(C, expected)


def test_cpu_benchmark():
    """Test benchmark function."""
    cpu = CPUMatMul()
    results = cpu.benchmark(size=64, num_trials=3)
    
    assert "mean_time" in results
    assert "gflops" in results
    assert results["mean_time"] > 0


# TODO: Add more tests
# - Test different dtypes
# - Test edge cases (empty matrices, etc.)
# - Test performance regression
