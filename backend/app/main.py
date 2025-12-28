"""
Photonic Accelerator API
========================

FastAPI backend providing simulation and benchmarking endpoints
for the Photonic AI Accelerator Simulator.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Literal
import numpy as np

from accelerator_sim.photonic_sim import PhotonicMatMul
from accelerator_sim.benchmark import EnergyModel, SpeedModel


# ============================================================================
# Pydantic Schemas
# ============================================================================

class SimulateRequest(BaseModel):
    """Request schema for /simulate endpoint."""
    matrix_size: int = Field(default=64, ge=2, le=512, description="Matrix dimension (NxN)")
    noise_stddev: float = Field(default=0.01, ge=0.0, le=1.0, description="Gaussian noise std dev")
    precision_bits: int = Field(default=16, ge=4, le=32, description="Quantization precision")
    topology: Literal["clements", "reck"] = Field(default="clements", description="MZI mesh topology")
    optical_loss: float = Field(default=0.05, ge=0.0, le=0.5, description="Optical transmission loss")
    coupling_loss: float = Field(default=0.02, ge=0.0, le=0.2, description="Coupling/interface loss")
    enable_wdm: bool = Field(default=True, description="Enable WDM multiplexing")
    num_wdm_channels: int = Field(default=4, ge=1, le=16, description="Number of WDM channels")


class SimulateResponse(BaseModel):
    """Response schema for /simulate endpoint."""
    matrix_size: int
    topology: str
    noise_stddev: float
    precision_bits: int
    
    # Result metrics
    mean_output_value: float
    std_output_value: float
    max_output_value: float
    min_output_value: float
    
    # Error compared to ideal
    mean_absolute_error: float
    relative_error: float
    
    # Performance estimates
    gflops: float
    computation_time_ms: float
    
    # Energy estimates
    total_power_mw: float
    num_mzis: int
    
    # Speed estimates
    latency_ns: float
    tops: float
    tops_per_watt: float


class BenchmarkRequest(BaseModel):
    """Request schema for /benchmark endpoint."""
    sizes: List[int] = Field(default=[64, 128, 256], description="Matrix sizes to benchmark")
    num_trials: int = Field(default=5, ge=1, le=50, description="Number of trials per size")
    noise_stddev: float = Field(default=0.01, ge=0.0, le=1.0, description="Noise level")
    precision_bits: int = Field(default=16, ge=4, le=32, description="Precision bits")
    topology: Literal["clements", "reck"] = Field(default="clements", description="Topology")


class BenchmarkResult(BaseModel):
    """Single benchmark result."""
    size: int
    topology: str
    mean_time_ms: float
    gflops: float
    total_power_mw: float
    latency_ns: float
    tops: float
    tops_per_watt: float
    num_mzis: int


class BenchmarkResponse(BaseModel):
    """Response schema for /benchmark endpoint."""
    results: List[BenchmarkResult]
    noise_stddev: float
    precision_bits: int


class TopologyInfo(BaseModel):
    """Information about a mesh topology."""
    name: str
    description: str
    mesh_type: str
    num_mzis_formula: str


# ============================================================================
# FastAPI Application
# ============================================================================

app = FastAPI(
    title="Photonic Accelerator Simulator API",
    description="""
    A high-fidelity simulator for photonic computing and AI acceleration.
    
    ## Features
    - Simulate photonic matrix multiplication with realistic noise and loss models
    - Compare Clements (rectangular) and Reck (triangular) mesh topologies
    - Benchmark with energy metrics (TOPS/W), latency, and accuracy analysis
    """,
    version="0.1.0"
)

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# Endpoints
# ============================================================================

@app.get("/")
async def root():
    """API root - health check."""
    return {
        "status": "ok",
        "message": "Photonic Accelerator Simulator API",
        "version": "0.1.0"
    }


@app.get("/topologies", response_model=List[TopologyInfo])
async def get_topologies():
    """Get available mesh topologies."""
    return [
        TopologyInfo(
            name="clements",
            description="Clements rectangular mesh - optimal for modern photonic processors",
            mesh_type="rectangular",
            num_mzis_formula="N(N-1)/2"
        ),
        TopologyInfo(
            name="reck",
            description="Reck triangular mesh - classic approach with simpler layout",
            mesh_type="triangular",
            num_mzis_formula="N(N-1)/2"
        )
    ]


@app.post("/simulate", response_model=SimulateResponse)
async def simulate(request: SimulateRequest):
    """
    Run a photonic matrix multiplication simulation.
    
    Simulates an NxN matrix multiplication with:
    - Optical loss and coupling loss
    - Gaussian thermal noise
    - Quantization effects
    - MZI mesh transfer function
    """
    try:
        # Create simulator
        sim = PhotonicMatMul(
            noise_stddev=request.noise_stddev,
            precision_bits=request.precision_bits,
            optical_loss=request.optical_loss,
            coupling_loss=request.coupling_loss,
            enable_wdm=request.enable_wdm,
            num_wdm_channels=request.num_wdm_channels
        )
        
        # Generate random test matrices
        np.random.seed(42)  # For reproducibility
        A = np.random.randn(request.matrix_size, request.matrix_size).astype(np.float32)
        B = np.random.randn(request.matrix_size, request.matrix_size).astype(np.float32)
        
        # Compute ideal result for comparison
        ideal_result = np.dot(A, B)
        
        # Run simulation
        import time
        start = time.perf_counter()
        result = sim.matmul(A, B)
        elapsed = (time.perf_counter() - start) * 1000  # ms
        
        # Calculate error metrics
        absolute_error = np.abs(result - ideal_result)
        mean_abs_error = float(np.mean(absolute_error))
        relative_error = float(np.mean(absolute_error / (np.abs(ideal_result) + 1e-8)))
        
        # Calculate GFLOPS
        flops = 2 * request.matrix_size ** 3
        gflops = flops / (elapsed / 1000) / 1e9
        
        # Energy and speed models
        energy_model = EnergyModel()
        speed_model = SpeedModel()
        
        power_metrics = energy_model.calculate_power(
            request.matrix_size, topology=request.topology
        )
        speed_metrics = speed_model.calculate_tops_per_watt(
            request.matrix_size, energy_model, topology=request.topology
        )
        
        return SimulateResponse(
            matrix_size=request.matrix_size,
            topology=request.topology,
            noise_stddev=request.noise_stddev,
            precision_bits=request.precision_bits,
            mean_output_value=float(np.mean(result)),
            std_output_value=float(np.std(result)),
            max_output_value=float(np.max(result)),
            min_output_value=float(np.min(result)),
            mean_absolute_error=mean_abs_error,
            relative_error=relative_error,
            gflops=gflops,
            computation_time_ms=elapsed,
            total_power_mw=power_metrics['total_power_mw'],
            num_mzis=power_metrics['num_mzis'],
            latency_ns=speed_metrics['total_latency_ns'],
            tops=speed_metrics['tops'],
            tops_per_watt=speed_metrics['tops_per_watt']
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/benchmark", response_model=BenchmarkResponse)
async def benchmark(request: BenchmarkRequest):
    """
    Run benchmarks across multiple matrix sizes.
    
    Returns performance metrics for each size including:
    - GFLOPS
    - Power consumption
    - Latency
    - TOPS/W efficiency
    """
    try:
        energy_model = EnergyModel()
        speed_model = SpeedModel()
        
        results = []
        
        for size in request.sizes:
            # Validate size
            if size < 2 or size > 1024:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid matrix size: {size}. Must be 2-1024."
                )
            
            # Create simulator
            sim = PhotonicMatMul(
                noise_stddev=request.noise_stddev,
                precision_bits=request.precision_bits
            )
            
            # Run benchmark
            bench_result = sim.benchmark(size, request.num_trials, warmup=2)
            
            # Get energy/speed metrics
            power_metrics = energy_model.calculate_power(size, topology=request.topology)
            speed_metrics = speed_model.calculate_tops_per_watt(
                size, energy_model, topology=request.topology
            )
            
            results.append(BenchmarkResult(
                size=size,
                topology=request.topology,
                mean_time_ms=bench_result['mean_time'] * 1000,
                gflops=bench_result['gflops'],
                total_power_mw=power_metrics['total_power_mw'],
                latency_ns=speed_metrics['total_latency_ns'],
                tops=speed_metrics['tops'],
                tops_per_watt=speed_metrics['tops_per_watt'],
                num_mzis=power_metrics['num_mzis']
            ))
        
        return BenchmarkResponse(
            results=results,
            noise_stddev=request.noise_stddev,
            precision_bits=request.precision_bits
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/energy-model")
async def get_energy_model():
    """Get current energy model parameters."""
    model = EnergyModel()
    return {
        "heater_power_per_mzi_mw": model.heater_power_per_mzi_mw,
        "laser_pump_power_mw": model.laser_pump_power_mw,
        "adc_power_per_channel_mw": model.adc_power_per_channel_mw,
        "dac_power_per_channel_mw": model.dac_power_per_channel_mw,
        "modulator_power_per_element_mw": model.modulator_power_per_element_mw,
        "detector_power_per_channel_mw": model.detector_power_per_channel_mw,
        "controller_overhead_mw": model.controller_overhead_mw
    }


@app.get("/speed-model")
async def get_speed_model():
    """Get current speed model parameters."""
    model = SpeedModel()
    return {
        "propagation_delay_per_mzi_ns": model.propagation_delay_per_mzi_ns,
        "modulator_response_ns": model.modulator_response_ns,
        "detector_response_ns": model.detector_response_ns,
        "adc_latency_ns": model.adc_latency_ns,
        "dac_latency_ns": model.dac_latency_ns,
        "controller_latency_ns": model.controller_latency_ns
    }


# ============================================================================
# Entry Point
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
