// Thin fetch wrapper around the Photon-Sim FastAPI backend.

const BASE = '/api'

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { 'Content-Type': 'application/json' },
    ...init,
  })
  if (!res.ok) {
    const detail = (await res.json().catch(() => null))?.detail
    // A rejected request lists each bad field; anything else is a plain message
    const message = Array.isArray(detail)
      ? detail
          .map((d) => [...d.loc.filter((l: unknown) => typeof l === 'string' && l !== 'body'), d.msg].join(' '))
          .join('; ')
      : detail
    throw new Error(message || `HTTP ${res.status} ${res.statusText}`)
  }
  return res.json() as Promise<T>
}

export const api = {
  get: <T>(path: string) => request<T>(path),
  post: <T>(path: string, body: unknown) =>
    request<T>(path, { method: 'POST', body: JSON.stringify(body) }),
  del: <T>(path: string) => request<T>(path, { method: 'DELETE' }),
}

export type Topology = 'clements' | 'reck'

export interface SimulateRequest {
  matrix_size: number
  noise_stddev: number
  precision_bits: number
  topology: Topology
  optical_loss: number
  coupling_loss: number
  seed: number
}

export interface SimulateResponse {
  matrix_size: number
  topology: string
  noise_stddev: number
  precision_bits: number
  mean_output_value: number
  std_output_value: number
  max_output_value: number
  min_output_value: number
  mean_absolute_error: number
  max_absolute_error: number
  relative_error: number
  frobenius_error: number
  snr_db: number
  gflops: number
  computation_time_ms: number
  power_breakdown: Record<string, number>
  total_power_mw: number
  num_mzis: number
  latency_breakdown: Record<string, number>
  latency_ns: number
  tops: number
  tops_per_watt: number
  energy_per_op_pj: number
}

export interface SweepPoint {
  variable_value: number
  accuracy: number
  relative_error: number
  mean_abs_error: number
  gflops: number
  tops: number
  tops_per_watt: number
  total_power_mw: number
  latency_ns: number
}

export interface SweepResponse {
  variable: string
  points: SweepPoint[]
  baseline: SimulateRequest
}

export interface ParetoPoint {
  noise_stddev: number
  precision_bits: number
  topology: string
  matrix_size: number
  accuracy: number
  relative_error: number
  mean_abs_error: number
  gflops: number
  tops: number
  tops_per_watt: number
  total_power_mw: number
  latency_ns: number
  num_mzis: number
  is_pareto: boolean
}

export interface ParetoResponse {
  points: ParetoPoint[]
  frontier_indices: number[]
  num_evaluated: number
  objectives: string[]
}

export interface DevicePreset {
  id: string
  name: string
  summary: string
  citation: string
  tags: string[]
  noise_stddev: number
  thermal_phase_shift_stddev: number
  precision_bits: number
  optical_loss: number
  coupling_loss: number
  topology: Topology
  heater_power_per_mzi_mw: number
  modulator_power_per_element_mw: number
  laser_pump_power_mw: number
}

export interface MeshVisualization {
  topology: string
  size: number
  nodes: { id: string; row: number; col: number; theta: number; phi: number }[]
  edges: { from_id: string; to_id: string }[]
  input_ports: string[]
  output_ports: string[]
  num_mzis: number
  mesh_depth: number
}

export interface MnistInferenceResponse {
  predicted_digit: number
  cpu_predicted_digit: number
  probabilities: number[]
  cpu_probabilities: number[]
  top_k: { digit: number; probability: number }[]
  simulation_time_ms: number
  cpu_latency_ms: number
  total_variation: number
}

export interface MnistEvaluateResponse {
  accuracy: number
  cpu_accuracy: number
  inference_time_s: number
  samples_per_second: number
  per_class_accuracy: Record<string, number>
  confusion_matrix: number[][]
}

export interface CalibrationResponse {
  size: number
  num_probes: number
  residual_before: number
  residual_after: number
  improvement_db: number
  condition_number: number
  probe_seed: number
}

export interface TrainMetric {
  epoch: number
  train_loss: number
  val_accuracy: number
  sigma: number
}

export interface TrainResponse {
  layer_sizes: number[]
  precision_bits: number
  history: TrainMetric[]
  final_val_accuracy: number
  weights_exported: boolean
}

export interface HealthResponse {
  status: string
  version: string
  torch_available: boolean
  mnist_ready: boolean
  hardware_aware_weights_ready: boolean
  hardware_aware_layer_sizes: number[] | null
}

export const defaultSimulateRequest = (): SimulateRequest => ({
  matrix_size: 64,
  noise_stddev: 0.015,
  precision_bits: 8,
  topology: 'clements',
  optical_loss: 0.05,
  coupling_loss: 0.02,
  seed: 42,
})
