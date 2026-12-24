"""Pydantic request/response schemas shared across API routers."""

from __future__ import annotations

from typing import Annotated, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


Topology = Literal["clements", "reck"]


class SimulateRequest(BaseModel):
    # Reject unknown fields, so a client cannot send a setting that does nothing
    model_config = ConfigDict(extra="forbid")

    matrix_size: int = Field(default=64, ge=2, le=512)
    noise_stddev: float = Field(default=0.01, ge=0.0, le=1.0)
    precision_bits: int = Field(default=16, ge=4, le=32)
    topology: Topology = "clements"
    optical_loss: float = Field(default=0.05, ge=0.0, le=0.5)
    coupling_loss: float = Field(default=0.02, ge=0.0, le=0.2)
    seed: int = 42


class SimulateResponse(BaseModel):
    matrix_size: int
    topology: str
    noise_stddev: float
    precision_bits: int

    mean_output_value: float
    std_output_value: float
    max_output_value: float
    min_output_value: float

    mean_absolute_error: float
    max_absolute_error: float
    relative_error: float
    frobenius_error: float
    snr_db: float

    gflops: float
    computation_time_ms: float

    power_breakdown: Dict[str, float]
    total_power_mw: float
    num_mzis: int

    latency_breakdown: Dict[str, float]
    latency_ns: float
    tops: float
    tops_per_watt: float

    energy_per_op_pj: float


class BenchmarkRequest(BaseModel):
    sizes: List[int] = Field(default_factory=lambda: [64, 128, 256])
    num_trials: int = Field(default=5, ge=1, le=50)
    noise_stddev: float = Field(default=0.01, ge=0.0, le=1.0)
    precision_bits: int = Field(default=16, ge=4, le=32)
    topology: Topology = "clements"


class BenchmarkResult(BaseModel):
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
    results: List[BenchmarkResult]
    noise_stddev: float
    precision_bits: int


class SweepAxis(BaseModel):
    variable: Literal["noise", "precision", "matrix_size", "optical_loss"]
    values: List[float]


class SweepRequest(BaseModel):
    axis: SweepAxis
    baseline: SimulateRequest = Field(default_factory=SimulateRequest)


class SweepPoint(BaseModel):
    variable_value: float
    accuracy: float
    relative_error: float
    mean_abs_error: float
    gflops: float
    tops: float
    tops_per_watt: float
    total_power_mw: float
    latency_ns: float


class SweepResponse(BaseModel):
    variable: str
    points: List[SweepPoint]
    baseline: SimulateRequest


class ParetoRequest(BaseModel):
    noise_levels: List[Annotated[float, Field(ge=0.0, le=1.0)]] = Field(default_factory=lambda: [0.0, 0.01, 0.025, 0.05, 0.1])
    precision_levels: List[Annotated[int, Field(ge=4, le=32)]] = Field(default_factory=lambda: [4, 6, 8, 16])
    topologies: List[Topology] = Field(default_factory=lambda: ["clements", "reck"])
    matrix_sizes: List[Annotated[int, Field(ge=2, le=512)]] = Field(default_factory=lambda: [64])
    seed: int = 0


class ParetoPointSchema(BaseModel):
    noise_stddev: float
    precision_bits: int
    topology: str
    matrix_size: int
    accuracy: float
    relative_error: float
    mean_abs_error: float
    gflops: float
    tops: float
    tops_per_watt: float
    total_power_mw: float
    latency_ns: float
    num_mzis: int
    is_pareto: bool


class ParetoResponse(BaseModel):
    points: List[ParetoPointSchema]
    frontier_indices: List[int]
    num_evaluated: int
    objectives: List[str]


class CalibrationRequest(BaseModel):
    matrix_size: int = Field(default=32, ge=4, le=256)
    num_probes: int = Field(default=128, ge=8, le=2048)
    noise_stddev: float = Field(default=0.02, ge=0.0, le=1.0)
    precision_bits: int = Field(default=8, ge=4, le=32)
    ridge: float = Field(default=1e-4, ge=0.0)
    seed: int = 0

    @model_validator(mode="after")
    def enough_probes(self) -> CalibrationRequest:
        if self.num_probes < self.matrix_size:
            raise ValueError("num_probes must be at least matrix_size")
        return self


class CalibrationResponse(BaseModel):
    size: int
    num_probes: int
    residual_before: float
    residual_after: float
    improvement_db: float
    condition_number: float
    probe_seed: int


class MnistInferenceRequest(BaseModel):
    """Pixels as 784-length flat list, 0..1 floats."""

    pixels: List[float] = Field(min_length=784, max_length=784)
    noise_stddev: float = Field(default=0.01, ge=0.0, le=1.0)
    precision_bits: int = Field(default=8, ge=4, le=32)
    use_hardware_aware_weights: bool = True


class MnistInferenceResponse(BaseModel):
    predicted_digit: int
    cpu_predicted_digit: int
    probabilities: List[float]
    cpu_probabilities: List[float]
    top_k: List[Dict[str, float]]
    simulation_time_ms: float
    cpu_latency_ms: float
    total_variation: float


class MnistSampleResponse(BaseModel):
    index: int
    label: int
    pixels: List[float]


class MnistEvaluateRequest(BaseModel):
    num_samples: int = Field(default=500, ge=50, le=5000)
    noise_stddev: float = Field(default=0.01, ge=0.0, le=1.0)
    precision_bits: int = Field(default=8, ge=4, le=32)
    use_hardware_aware_weights: bool = True


class MnistEvaluateResponse(BaseModel):
    accuracy: float
    cpu_accuracy: float
    inference_time_s: float
    samples_per_second: float
    per_class_accuracy: Dict[str, float]
    confusion_matrix: List[List[int]]


class TrainRequest(BaseModel):
    layer_sizes: List[int] = Field(default_factory=lambda: [784, 128, 10])
    precision_bits: int = Field(default=8, ge=4, le=32)
    noise_start: float = Field(default=0.0, ge=0.0, le=0.5)
    noise_end: float = Field(default=0.02, ge=0.0, le=0.5)
    epochs: int = Field(default=2, ge=1, le=10)
    batch_size: int = Field(default=128, ge=16, le=512)
    learning_rate: float = Field(default=1e-3, gt=0.0, le=0.1)
    train_samples: int = Field(default=2000, ge=200, le=60000)
    val_samples: int = Field(default=500, ge=50, le=10000)

    @field_validator("layer_sizes")
    @classmethod
    def fits_mnist(cls, v: List[int]) -> List[int]:
        if len(v) < 2 or v[0] != 784 or v[-1] != 10 or min(v) < 1:
            raise ValueError("layer_sizes must start at 784, end at 10 and be positive")
        return v


class TrainMetric(BaseModel):
    epoch: int
    train_loss: float
    val_accuracy: float
    sigma: float


class TrainResponse(BaseModel):
    layer_sizes: List[int]
    precision_bits: int
    history: List[TrainMetric]
    final_val_accuracy: float
    weights_exported: bool


class MeshVisualizationRequest(BaseModel):
    size: int = Field(default=8, ge=2, le=32)
    topology: Topology = "clements"
    thermal_phase_shift_stddev: float = Field(default=0.0, ge=0.0, le=0.5)
    seed: int = 0


class MeshNode(BaseModel):
    id: str
    row: int
    col: int
    theta: float
    phi: float


class MeshEdge(BaseModel):
    from_id: str
    to_id: str


class MeshVisualizationResponse(BaseModel):
    topology: str
    size: int
    nodes: List[MeshNode]
    edges: List[MeshEdge]
    input_ports: List[str]
    output_ports: List[str]
    num_mzis: int
    mesh_depth: int


class PresetSchema(BaseModel):
    id: str
    name: str
    summary: str
    citation: str
    tags: List[str]
    noise_stddev: float
    thermal_phase_shift_stddev: float
    precision_bits: int
    optical_loss: float
    coupling_loss: float
    topology: str
    heater_power_per_mzi_mw: float
    modulator_power_per_element_mw: float
    laser_pump_power_mw: float


class HealthResponse(BaseModel):
    status: str
    version: str
    torch_available: bool
    mnist_ready: bool
    hardware_aware_weights_ready: bool
    hardware_aware_layer_sizes: Optional[List[int]] = None
