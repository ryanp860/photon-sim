"""
CPU Baseline Matrix Multiplication
===================================

Implements standard CPU-based matrix multiplication using NumPy
as a performance baseline for comparison with photonic simulation.
"""
import os

os.environ['OMP_NUM_THREADS'] = '16'  # Set to your physical core count
os.environ['MKL_NUM_THREADS'] = '16'
os.environ['OPENBLAS_NUM_THREADS'] = '16'
os.environ['BLIS_NUM_THREADS'] = '16'

import numpy as np
import time
from typing import Tuple, Dict
import tracemalloc


class CPUMatMul:
    """
    CPU-based matrix multiplication using NumPy's optimized BLAS routines.
    
    This serves as the baseline for comparing performance and accuracy
    against the photonic-inspired accelerator simulation.
    """
    
    def __init__(self, dtype=np.float32, num_threads=None):
        self.dtype = dtype
        
        # Optimize thread count
        if num_threads:
            os.environ['OMP_NUM_THREADS'] = str(num_threads)
            os.environ['MKL_NUM_THREADS'] = str(num_threads)
            os.environ['OPENBLAS_NUM_THREADS'] = str(num_threads)
        
        # Log what BLAS we're using
        self._log_blas_info()
    
    def _log_blas_info(self):
        """Log BLAS configuration for reproducibility."""
        config = np.__config__.show()
        print(f"NumPy BLAS Configuration:")
        print(config)
    
    def matmul(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """
        Matrix multiply using optimized BLAS.
        
        This is your baseline - represents state-of-the-art
        CPU performance for matrix operations.
        """
        #check shapes
        if A.shape[1] != B.shape[0]:
            raise ValueError(f"Incompatible shapes for matmul: {A.shape} and {B.shape}")
        return np.dot(A.astype(self.dtype), B.astype(self.dtype))

    def benchmark(self, size: int, num_trials: int = 10, warmup: int = 3) -> Dict[str, float]:
        """
        Benchmark matrix multiplication for square matrices of given size.
        
        Args:
            size: Dimension of square matrices (size x size)
            num_trials: Number of trials to average over
            warmup: Number of warmup iterations (discarded)
            
        Returns:
            Dictionary with timing and performance statistics
        """
        
        # Generate test matrices
        A = np.random.randn(size, size).astype(self.dtype)
        B = np.random.randn(size, size).astype(self.dtype)
        
        # Warmup phase: Let CPU caches and frequency scaling settle
        for _ in range(warmup):
            _ = self.matmul(A, B)
        
        # Start memory tracking (Python allocations only)
        tracemalloc.start()
        
        # Benchmark phase
        times = []
        for _ in range(num_trials):
            # Regenerate matrices to avoid cache effects
            A_trial = np.random.randn(size, size).astype(self.dtype)
            B_trial = np.random.randn(size, size).astype(self.dtype)
            
            start = time.perf_counter()
            C = self.matmul(A_trial, B_trial)
            end = time.perf_counter()
            
            times.append(end - start)
            del C, A_trial, B_trial
        
        # Get memory info
        current_mem, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        
        times = np.array(times)
        
        # Calculate GFLOPS
        # Matrix multiply: C = A @ B requires 2*N^3 FLOPs
        flops = 2 * size**3
        mean_time = np.mean(times)
        gflops = flops / mean_time / 1e9
        
        # Calculate theoretical memory usage
        bytes_per_element = np.dtype(self.dtype).itemsize
        theoretical_memory_mb = (3 * size**2 * bytes_per_element) / 1024**2
        
        # Calculate bandwidth
        data_moved_gb = (3 * size**2 * bytes_per_element) / 1e9
        bandwidth_gbs = data_moved_gb / mean_time
        
        # Coefficient of variation (stability measure)
        cv = (np.std(times) / mean_time) * 100
        
        # Standard error and 95% confidence interval
        sem = np.std(times) / np.sqrt(num_trials)
        ci_95 = 1.96 * sem
        
        return {
            # Timing statistics
            "mean_time": mean_time,
            "std_time": np.std(times),
            "min_time": np.min(times),
            "max_time": np.max(times),
            "median_time": np.median(times),
            "sem": sem,
            "ci_95": ci_95,
            
            # Performance metrics
            "gflops": gflops,
            "bandwidth_gbs": bandwidth_gbs,
            
            # Memory statistics (Python allocations only)
            "peak_memory_mb": peak_mem / 1024**2,
            "current_memory_mb": current_mem / 1024**2,
            "theoretical_memory_mb": theoretical_memory_mb,
            
            # Quality metrics
            "coefficient_variation_pct": cv,
            "num_trials": num_trials,
            "warmup_iterations": warmup,
            
            # Configuration
            "matrix_size": size,
            "dtype": str(self.dtype),
            "backend": self.get_name()
        }

    
    def get_name(self) -> str:
        """Return the name of this backend."""
        return "CPU (NumPy)"


    # Add support for batched matrix multiplication
    def batched_matmul(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """
        Perform batched matrix multiplication.
        
        Args:
            A: Input tensor of shape (batch_size, M, K)
            B: Input tensor of shape (batch_size, K, N)
            
        Returns:
            Result tensor of shape (batch_size, M, N)
        """
        if A.ndim != 3 or B.ndim != 3:
            raise ValueError("Input tensors must be 3-dimensional for batched matmul.")
        if A.shape[0] != B.shape[0]:
            raise ValueError("Batch sizes of A and B must match.")
        if A.shape[2] != B.shape[1]:
            raise ValueError(f"Incompatible shapes for batched matmul: {A.shape} and {B.shape}")
        A = self._apply_optical_loss(A)
        B = self._apply_optical_loss(B)
        result = np.matmul(A, B)  # batched matmul
        result = self._add_photonic_noise(result)
        result = self._apply_precision_constraint(result)
        return result
    # TODO: Implement different precision modes (float16, float64, etc.)

    # TODO: Add multi-threading control options
