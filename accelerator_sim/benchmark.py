"""
Professional Benchmarking Suite
===============================

Comprehensive benchmarking comparing CPU and photonic backends
with energy metrics, TOPS/W calculations, latency measurements,
and CSV export for analysis.
"""

import time
import json
import csv
import tracemalloc
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

from tqdm import tqdm

from .baseline_cpu import CPUMatMul
from .photonic_sim import PhotonicMatMul
from .engine import (
    SimpleMLP,
    PhotonicInferenceEngine,
    MNISTDataLoader,
    create_mnist_inference_engine
)


class EnergyModel:
    """
    Detailed energy consumption model for photonic hardware.
    
    Models various power sources in a photonic accelerator:
    - Static heater power for thermal phase shifters
    - Laser pump power
    - ADC/DAC overhead
    - Modulator power
    """
    
    def __init__(
        self,
        heater_power_per_mzi_mw: float = 25.0,
        laser_pump_power_mw: float = 100.0,
        adc_power_per_channel_mw: float = 25.0,
        dac_power_per_channel_mw: float = 25.0,
        modulator_power_per_element_mw: float = 5.0,
        detector_power_per_channel_mw: float = 2.0,
        controller_overhead_mw: float = 50.0
    ):
        """
        Initialize energy model with component power values.
        
        Args:
            heater_power_per_mzi_mw: Static heater power per MZI (mW)
            laser_pump_power_mw: Fixed laser pump power (mW)
            adc_power_per_channel_mw: ADC power per input channel (mW)
            dac_power_per_channel_mw: DAC power per input channel (mW)
            modulator_power_per_element_mw: Modulator power per element (mW)
            detector_power_per_channel_mw: Photodetector power (mW)
            controller_overhead_mw: Fixed controller overhead (mW)
        """
        self.heater_power_per_mzi_mw = heater_power_per_mzi_mw
        self.laser_pump_power_mw = laser_pump_power_mw
        self.adc_power_per_channel_mw = adc_power_per_channel_mw
        self.dac_power_per_channel_mw = dac_power_per_channel_mw
        self.modulator_power_per_element_mw = modulator_power_per_element_mw
        self.detector_power_per_channel_mw = detector_power_per_channel_mw
        self.controller_overhead_mw = controller_overhead_mw
    
    def calculate_num_mzis(self, N: int, topology: str = 'clements') -> int:
        """
        Calculate number of MZIs for NxN unitary matrix.
        
        Args:
            N: Matrix dimension
            topology: 'clements' or 'reck'
            
        Returns:
            Number of MZI elements
        """
        if topology == 'clements':
            # Clements: N(N-1)/2 MZIs
            return N * (N - 1) // 2
        elif topology == 'reck':
            # Reck: N(N-1)/2 MZIs (same count, different arrangement)
            return N * (N - 1) // 2
        else:
            return N - 1  # Simple linear mesh
    
    def calculate_power(
        self,
        matrix_size: int,
        num_channels: int = 1,
        topology: str = 'clements'
    ) -> Dict[str, float]:
        """
        Calculate total power consumption.
        
        Args:
            matrix_size: Size of matrix (N for NxN)
            num_channels: Number of WDM channels
            topology: MZI mesh topology
            
        Returns:
            Dict with power breakdown in mW
        """
        num_mzis = self.calculate_num_mzis(matrix_size, topology)
        
        breakdown = {
            'heater_power_mw': num_mzis * self.heater_power_per_mzi_mw,
            'laser_power_mw': self.laser_pump_power_mw * num_channels,
            'adc_power_mw': matrix_size * self.adc_power_per_channel_mw,
            'dac_power_mw': matrix_size * self.dac_power_per_channel_mw,
            'modulator_power_mw': matrix_size * self.modulator_power_per_element_mw,
            'detector_power_mw': matrix_size * self.detector_power_per_channel_mw,
            'controller_power_mw': self.controller_overhead_mw
        }
        
        breakdown['total_power_mw'] = sum(breakdown.values())
        breakdown['total_power_w'] = breakdown['total_power_mw'] / 1000.0
        breakdown['num_mzis'] = num_mzis
        
        return breakdown
    
    def calculate_energy_per_op(
        self,
        matrix_size: int,
        latency_ns: float,
        topology: str = 'clements'
    ) -> Dict[str, float]:
        """
        Calculate energy per operation.
        
        Args:
            matrix_size: Size of matrix
            latency_ns: Operation latency in nanoseconds
            topology: MZI mesh topology
            
        Returns:
            Dict with energy metrics
        """
        power = self.calculate_power(matrix_size, topology=topology)
        
        # Energy = Power × Time
        latency_s = latency_ns * 1e-9
        energy_j = power['total_power_w'] * latency_s
        energy_pj = energy_j * 1e12  # picojoules
        
        # FLOPs for matrix multiply: 2*N^3
        flops = 2 * matrix_size ** 3
        
        # Energy per FLOP
        energy_per_flop_pj = energy_pj / flops if flops > 0 else 0
        
        return {
            **power,
            'latency_ns': latency_ns,
            'energy_j': energy_j,
            'energy_pj': energy_pj,
            'energy_per_flop_pj': energy_per_flop_pj,
            'flops': flops
        }


class SpeedModel:
    """
    Speed/Latency model for photonic accelerator.
    
    Models optical propagation time and processing latency.
    """
    
    def __init__(
        self,
        propagation_delay_per_mzi_ns: float = 0.1,
        modulator_response_ns: float = 0.5,
        detector_response_ns: float = 1.0,
        adc_latency_ns: float = 2.0,
        dac_latency_ns: float = 1.0,
        controller_latency_ns: float = 5.0
    ):
        """
        Initialize speed model.
        
        Args:
            propagation_delay_per_mzi_ns: Light transit time per MZI (ns)
            modulator_response_ns: Modulator switching time (ns)
            detector_response_ns: Photodetector response time (ns)
            adc_latency_ns: ADC conversion time (ns)
            dac_latency_ns: DAC conversion time (ns)
            controller_latency_ns: Digital controller overhead (ns)
        """
        self.propagation_delay_per_mzi_ns = propagation_delay_per_mzi_ns
        self.modulator_response_ns = modulator_response_ns
        self.detector_response_ns = detector_response_ns
        self.adc_latency_ns = adc_latency_ns
        self.dac_latency_ns = dac_latency_ns
        self.controller_latency_ns = controller_latency_ns
    
    def calculate_mesh_depth(self, N: int, topology: str = 'clements') -> int:
        """
        Calculate optical path depth through mesh.
        
        Args:
            N: Matrix dimension
            topology: Mesh topology
            
        Returns:
            Number of MZI stages in longest path
        """
        if topology == 'clements':
            # Clements mesh: ~N stages
            return N
        elif topology == 'reck':
            # Reck mesh: ~2N-3 stages
            return 2 * N - 3 if N > 1 else 1
        else:
            return N - 1
    
    def calculate_latency(
        self,
        matrix_size: int,
        topology: str = 'clements'
    ) -> Dict[str, float]:
        """
        Calculate end-to-end latency.
        
        Args:
            matrix_size: Size of matrix
            topology: Mesh topology
            
        Returns:
            Dict with latency breakdown in nanoseconds
        """
        mesh_depth = self.calculate_mesh_depth(matrix_size, topology)
        
        breakdown = {
            'dac_latency_ns': self.dac_latency_ns,
            'modulator_latency_ns': self.modulator_response_ns,
            'propagation_latency_ns': mesh_depth * self.propagation_delay_per_mzi_ns,
            'detector_latency_ns': self.detector_response_ns,
            'adc_latency_ns': self.adc_latency_ns,
            'controller_latency_ns': self.controller_latency_ns,
            'mesh_depth': mesh_depth
        }
        
        breakdown['total_latency_ns'] = sum(
            v for k, v in breakdown.items() if k.endswith('_ns')
        )
        
        return breakdown
    
    def calculate_tops(
        self,
        matrix_size: int,
        topology: str = 'clements'
    ) -> Dict[str, float]:
        """
        Calculate TOPS (Tera-Operations Per Second).
        
        Args:
            matrix_size: Size of matrix
            topology: Mesh topology
            
        Returns:
            Dict with TOPS metrics
        """
        latency = self.calculate_latency(matrix_size, topology)
        latency_s = latency['total_latency_ns'] * 1e-9
        
        # Operations per inference: 2*N^3 for matmul
        ops = 2 * matrix_size ** 3
        
        # Operations per second
        ops_per_second = ops / latency_s if latency_s > 0 else 0
        tops = ops_per_second / 1e12
        
        return {
            **latency,
            'operations': ops,
            'ops_per_second': ops_per_second,
            'tops': tops
        }
    
    def calculate_tops_per_watt(
        self,
        matrix_size: int,
        energy_model: EnergyModel,
        topology: str = 'clements'
    ) -> Dict[str, float]:
        """
        Calculate TOPS/W efficiency metric.
        
        Args:
            matrix_size: Size of matrix
            energy_model: EnergyModel instance
            topology: Mesh topology
            
        Returns:
            Dict with TOPS/W and related metrics
        """
        tops_metrics = self.calculate_tops(matrix_size, topology)
        power_metrics = energy_model.calculate_power(matrix_size, topology=topology)
        
        tops = tops_metrics['tops']
        power_w = power_metrics['total_power_w']
        
        tops_per_watt = tops / power_w if power_w > 0 else 0
        
        return {
            **tops_metrics,
            **power_metrics,
            'tops_per_watt': tops_per_watt
        }


class Benchmark:
    """
    Comprehensive benchmark suite for comparing CPU and photonic backends.
    """
    
    def __init__(self, output_dir: str = "results"):
        """
        Initialize benchmark suite.
        
        Args:
            output_dir: Directory to save results
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.results = []
        self.energy_model = EnergyModel()
        self.speed_model = SpeedModel()
    
    def benchmark_matmul(
        self,
        sizes: List[int] = [64, 128, 256, 512],
        num_trials: int = 10,
        warmup: int = 3,
        topologies: List[str] = ['clements', 'reck']
    ) -> List[Dict]:
        """
        Benchmark matrix multiplication across different sizes and topologies.
        
        Args:
            sizes: List of matrix dimensions to test
            num_trials: Number of trials per configuration
            warmup: Number of warmup iterations
            topologies: Mesh topologies to test
            
        Returns:
            List of result dicts
        """
        cpu_backend = CPUMatMul()
        results = []
        
        # CPU baseline
        print("Benchmarking CPU baseline...")
        for size in tqdm(sizes, desc="CPU sizes"):
            cpu_result = cpu_backend.benchmark(size, num_trials, warmup)
            results.append({
                "backend": "CPU",
                "topology": "N/A",
                "size": size,
                **cpu_result
            })
        
        # Photonic backends
        for topology in topologies:
            print(f"\nBenchmarking Photonic ({topology})...")
            for size in tqdm(sizes, desc=f"Photonic {topology}"):
                photonic_backend = PhotonicMatMul()
                
                # Benchmark
                photonic_result = photonic_backend.benchmark(size, num_trials, warmup)
                
                # Add energy and speed metrics
                energy_metrics = self.energy_model.calculate_power(size, topology=topology)
                speed_metrics = self.speed_model.calculate_tops_per_watt(
                    size, self.energy_model, topology=topology
                )
                
                results.append({
                    "backend": "Photonic",
                    "topology": topology,
                    "size": size,
                    **photonic_result,
                    **energy_metrics,
                    **speed_metrics
                })
        
        self.results.extend(results)
        return results
    
    def benchmark_accuracy(
        self,
        size: int = 256,
        num_samples: int = 100,
        noise_levels: List[float] = [0.0, 0.01, 0.05, 0.1]
    ) -> List[Dict]:
        """
        Compare accuracy between CPU and photonic backends.
        
        Args:
            size: Matrix dimension for testing
            num_samples: Number of random matrices to test
            noise_levels: Noise levels to test
            
        Returns:
            List of result dicts
        """
        cpu_backend = CPUMatMul()
        results = []
        
        for noise in noise_levels:
            photonic_backend = PhotonicMatMul(noise_stddev=noise)
            errors = []
            
            for _ in tqdm(range(num_samples), desc=f"Noise={noise:.3f}"):
                A = np.random.randn(size, size).astype(np.float32)
                B = np.random.randn(size, size).astype(np.float32)
                
                cpu_result = cpu_backend.matmul(A, B)
                photonic_result = photonic_backend.matmul(A, B)
                
                absolute_error = np.abs(cpu_result - photonic_result)
                relative_error = absolute_error / (np.abs(cpu_result) + 1e-8)
                
                errors.append({
                    "mean_abs_error": float(np.mean(absolute_error)),
                    "max_abs_error": float(np.max(absolute_error)),
                    "mean_rel_error": float(np.mean(relative_error)),
                    "frobenius_error": float(np.linalg.norm(absolute_error, 'fro'))
                })
            
            # Aggregate
            result = {
                "noise_stddev": noise,
                "size": size,
                "num_samples": num_samples,
                "mean_abs_error": np.mean([e["mean_abs_error"] for e in errors]),
                "std_abs_error": np.std([e["mean_abs_error"] for e in errors]),
                "mean_rel_error": np.mean([e["mean_rel_error"] for e in errors]),
                "mean_frobenius_error": np.mean([e["frobenius_error"] for e in errors])
            }
            results.append(result)
        
        self.results.extend(results)
        return results
    
    def benchmark_ai_inference(
        self,
        noise_levels: List[float] = [0.0, 0.01, 0.05, 0.1],
        precision_levels: List[int] = [8, 16, 32],
        num_test_samples: int = 1000
    ) -> List[Dict]:
        """
        Benchmark AI inference accuracy under various conditions.
        
        Args:
            noise_levels: Noise levels to test
            precision_levels: Precision bits to test
            num_test_samples: Number of test samples
            
        Returns:
            List of result dicts
        """
        print("Loading MNIST data...")
        loader = MNISTDataLoader()
        data = loader.load()
        
        test_images = data['test_images'][:num_test_samples]
        test_labels = data['test_labels'][:num_test_samples]
        
        results = []
        
        for precision in precision_levels:
            for noise in noise_levels:
                print(f"Testing precision={precision}, noise={noise:.3f}...")
                
                engine, _ = create_mnist_inference_engine(
                    simulator_config={
                        "noise_stddev": noise,
                        "precision_bits": precision
                    }
                )
                
                eval_result = engine.evaluate_accuracy(test_images, test_labels)
                
                # Add energy metrics
                energy_metrics = self.energy_model.calculate_power(256, topology='clements')
                speed_metrics = self.speed_model.calculate_tops_per_watt(
                    256, self.energy_model, topology='clements'
                )
                
                results.append({
                    "noise_stddev": noise,
                    "precision_bits": precision,
                    "accuracy": eval_result["accuracy"],
                    "inference_time_s": eval_result["inference_time_s"],
                    "samples_per_second": eval_result["samples_per_second"],
                    **energy_metrics,
                    **speed_metrics
                })
        
        self.results.extend(results)
        return results
    
    def save_to_csv(self, results: List[Dict], filename: str):
        """
        Save results to CSV file.
        
        Args:
            results: List of result dicts
            filename: Output filename (without extension)
        """
        if not results:
            print("No results to save")
            return
        
        filepath = self.output_dir / f"{filename}.csv"
        
        # Get all keys
        all_keys = set()
        for r in results:
            all_keys.update(r.keys())
        
        # Remove non-serializable keys
        all_keys = [k for k in sorted(all_keys) if not k.startswith('class_')]
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction='ignore')
            writer.writeheader()
            for r in results:
                # Filter out non-serializable values
                clean_r = {k: v for k, v in r.items() if not callable(v)}
                writer.writerow(clean_r)
        
        print(f"Saved results to {filepath}")
    
    def save_results(self, filename: Optional[str] = None):
        """
        Save all benchmark results to disk.
        
        Args:
            filename: Optional custom filename
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"benchmark_{timestamp}"
        
        # Save as CSV
        self.save_to_csv(self.results, filename)
        
        # Save as JSON
        json_path = self.output_dir / f"{filename}.json"
        
        # Clean results for JSON serialization
        clean_results = []
        for r in self.results:
            clean_r = {}
            for k, v in r.items():
                if isinstance(v, np.ndarray):
                    clean_r[k] = v.tolist()
                elif isinstance(v, (np.floating, np.integer)):
                    clean_r[k] = float(v)
                elif isinstance(v, dict):
                    clean_r[k] = {
                        kk: float(vv) if isinstance(vv, (np.floating, np.integer)) else vv
                        for kk, vv in v.items()
                    }
                else:
                    clean_r[k] = v
            clean_results.append(clean_r)
        
        with open(json_path, 'w') as f:
            json.dump(clean_results, f, indent=2, default=str)
        print(f"Saved JSON results to {json_path}")
    
    def run_full_suite(
        self,
        quick: bool = False
    ) -> Dict[str, List[Dict]]:
        """
        Run complete benchmark suite.
        
        Args:
            quick: If True, run with reduced parameters for quick testing
            
        Returns:
            Dict with all benchmark results
        """
        print("=" * 60)
        print("PHOTONIC AI ACCELERATOR BENCHMARK SUITE")
        print("=" * 60)
        
        if quick:
            sizes = [64, 128]
            num_trials = 3
            noise_levels = [0.0, 0.05]
            precision_levels = [16]
            num_test_samples = 500
        else:
            sizes = [64, 128, 256, 512]
            num_trials = 10
            noise_levels = [0.0, 0.01, 0.05, 0.1]
            precision_levels = [8, 16, 32]
            num_test_samples = 1000
        
        all_results = {}
        
        print("\n[1/3] Benchmarking Matrix Multiplication...")
        all_results['matmul'] = self.benchmark_matmul(
            sizes=sizes, num_trials=num_trials
        )
        
        print("\n[2/3] Benchmarking Accuracy...")
        all_results['accuracy'] = self.benchmark_accuracy(
            size=128, num_samples=50, noise_levels=noise_levels
        )
        
        print("\n[3/3] Benchmarking AI Inference...")
        all_results['ai_inference'] = self.benchmark_ai_inference(
            noise_levels=noise_levels,
            precision_levels=precision_levels,
            num_test_samples=num_test_samples
        )
        
        print("\n[✓] Benchmark complete!")
        self.save_results()
        
        return all_results


def run_quick_benchmark():
    """Run a quick benchmark for testing."""
    benchmark = Benchmark()
    return benchmark.run_full_suite(quick=True)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Photonic Accelerator Benchmark")
    parser.add_argument("--quick", action="store_true", help="Run quick benchmark")
    parser.add_argument("--output-dir", default="results", help="Output directory")
    args = parser.parse_args()
    
    benchmark = Benchmark(output_dir=args.output_dir)
    benchmark.run_full_suite(quick=args.quick)
