#!/usr/bin/env python3
"""
Photonic AI Accelerator Simulator - Main Entry Point
=====================================================

CLI tool for running benchmarks and comparisons between CPU and
photonic-inspired AI acceleration.
"""

import argparse
import sys
from pathlib import Path

# Remove sys.path manipulation - uv handles this
from src.benchmark import Benchmark
from src.visualize import Visualizer
from src.utils import load_config, setup_logging, set_random_seed


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Photonic AI Accelerator Simulator"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--mode",
        type=str,
        choices=["benchmark", "visualize", "full"],
        default="full",
        help="Operation mode"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory for results"
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility"
    )
    
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level"
    )
    
    # TODO: Add more CLI options
    # - Matrix sizes to test
    # - Number of trials
    # - Backend selection
    # - AI workload parameters
    
    return parser.parse_args()


def run_benchmark(config: dict, output_dir: str):
    """Run benchmark suite."""
    print("\n" + "="*60)
    print("RUNNING BENCHMARK SUITE")
    print("="*60 + "\n")
    
    benchmark = Benchmark(output_dir=output_dir)
    
    # Matrix multiplication benchmarks
    matmul_sizes = config.get("matmul", {}).get("sizes", [64, 128, 256, 512])
    num_trials = config.get("matmul", {}).get("num_trials", 10)
    
    matmul_df = benchmark.benchmark_matmul(sizes=matmul_sizes, num_trials=num_trials)
    print("\nMatrix Multiplication Results:")
    print(matmul_df)
    
    # Accuracy benchmarks
    accuracy_df = benchmark.benchmark_accuracy(size=256, num_samples=50)
    print("\nAccuracy Analysis:")
    print(accuracy_df.describe())
    
    # Save results
    benchmark.save_results()
    
    return matmul_df, accuracy_df


def run_visualization(output_dir: str, matmul_df=None, accuracy_df=None):
    """Generate visualizations."""
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60 + "\n")
    
    viz = Visualizer(output_dir=output_dir)
    
    if matmul_df is not None:
        viz.plot_performance_comparison(matmul_df)
    
    if accuracy_df is not None:
        viz.plot_accuracy_analysis(accuracy_df)
    
    if matmul_df is not None and accuracy_df is not None:
        viz.plot_speedup_vs_accuracy(matmul_df, accuracy_df)


def main():
    """Main entry point."""
    args = parse_args()
    
    # Setup
    setup_logging(level=args.log_level)
    set_random_seed(args.seed)
    
    # Load configuration
    try:
        config = load_config(args.config)
    except FileNotFoundError:
        print(f"Warning: Config file not found. Using defaults.")
        config = {}
    
    # Run requested mode
    if args.mode in ["benchmark", "full"]:
        matmul_df, accuracy_df = run_benchmark(config, args.output_dir)
    
    if args.mode in ["visualize", "full"]:
        if args.mode == "full":
            run_visualization(args.output_dir, matmul_df, accuracy_df)
        else:
            # TODO: Load results from files for visualization-only mode
            print("Visualization-only mode: TODO - load previous results")
    
    print("\n" + "="*60)
    print("COMPLETE!")
    print("="*60)
    print(f"\nResults saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()


# TODO: Add interactive mode with prompt toolkit
# TODO: Add Streamlit dashboard option
# TODO: Add experiment tracking integration
