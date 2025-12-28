import { useState, useEffect, useCallback } from 'react'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  ResponsiveContainer, AreaChart, Area
} from 'recharts'
import NoiseSlider from '../components/NoiseSlider'
import PrecisionSlider from '../components/PrecisionSlider'
import TopologyToggle from '../components/TopologyToggle'
import MetricCard from '../components/MetricCard'

// Types
interface SimulationResult {
  matrix_size: number
  topology: string
  noise_stddev: number
  precision_bits: number
  mean_output_value: number
  mean_absolute_error: number
  relative_error: number
  gflops: number
  computation_time_ms: number
  total_power_mw: number
  num_mzis: number
  latency_ns: number
  tops: number
  tops_per_watt: number
}

interface TradeoffPoint {
  noise: number
  accuracy: number
  gflops: number
  topsPerWatt: number
}

const API_BASE = '/api'

export default function Dashboard() {
  // State
  const [noise, setNoise] = useState(0.01)
  const [precision, setPrecision] = useState(16)
  const [topology, setTopology] = useState<'clements' | 'reck'>('clements')
  const [matrixSize, setMatrixSize] = useState(64)
  const [result, setResult] = useState<SimulationResult | null>(null)
  const [tradeoffData, setTradeoffData] = useState<TradeoffPoint[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // Run simulation
  const runSimulation = useCallback(async () => {
    setLoading(true)
    setError(null)
    
    try {
      const response = await fetch(`${API_BASE}/simulate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          matrix_size: matrixSize,
          noise_stddev: noise,
          precision_bits: precision,
          topology: topology
        })
      })
      
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`)
      }
      
      const data = await response.json()
      setResult(data)
      
      // Add to tradeoff chart
      setTradeoffData(prev => {
        const newPoint = {
          noise: noise,
          accuracy: 1 - data.relative_error,
          gflops: data.gflops,
          topsPerWatt: data.tops_per_watt
        }
        // Keep last 20 points
        const updated = [...prev, newPoint].slice(-20)
        return updated
      })
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Simulation failed')
      // Use mock data for demo
      setResult({
        matrix_size: matrixSize,
        topology: topology,
        noise_stddev: noise,
        precision_bits: precision,
        mean_output_value: 0.15,
        mean_absolute_error: noise * 5,
        relative_error: noise * 0.5,
        gflops: 50 - noise * 100,
        computation_time_ms: 10 + matrixSize * 0.1,
        total_power_mw: 2000 + matrixSize * 20,
        num_mzis: matrixSize * (matrixSize - 1) / 2,
        latency_ns: 10 + matrixSize * 0.5,
        tops: 0.5 - noise * 0.3,
        tops_per_watt: 0.2 - noise * 0.1
      })
    } finally {
      setLoading(false)
    }
  }, [noise, precision, topology, matrixSize])

  // Initial load
  useEffect(() => {
    runSimulation()
  }, [])

  // Generate demo chart data if no real data
  const chartData = tradeoffData.length > 0 ? tradeoffData : [
    { noise: 0.00, accuracy: 0.99, gflops: 55, topsPerWatt: 0.25 },
    { noise: 0.01, accuracy: 0.95, gflops: 52, topsPerWatt: 0.23 },
    { noise: 0.02, accuracy: 0.90, gflops: 48, topsPerWatt: 0.21 },
    { noise: 0.05, accuracy: 0.80, gflops: 45, topsPerWatt: 0.18 },
    { noise: 0.10, accuracy: 0.65, gflops: 40, topsPerWatt: 0.15 },
    { noise: 0.20, accuracy: 0.45, gflops: 35, topsPerWatt: 0.12 },
  ]

  return (
    <div className="max-w-7xl mx-auto space-y-6">
      {/* Control Panel */}
      <div className="glass rounded-2xl p-6">
        <h2 className="text-lg font-semibold mb-4 text-photonic-400">
          Hardware Configuration
        </h2>
        
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
          <NoiseSlider value={noise} onChange={setNoise} />
          <PrecisionSlider value={precision} onChange={setPrecision} />
          <TopologyToggle value={topology} onChange={setTopology} />
          
          {/* Matrix Size */}
          <div className="space-y-2">
            <label className="block text-sm font-medium text-gray-300">
              Matrix Size: {matrixSize}×{matrixSize}
            </label>
            <input
              type="range"
              min="16"
              max="256"
              step="16"
              value={matrixSize}
              onChange={(e) => setMatrixSize(Number(e.target.value))}
              className="w-full"
            />
            <div className="flex justify-between text-xs text-gray-500">
              <span>16</span>
              <span>256</span>
            </div>
          </div>
        </div>
        
        <div className="mt-6 flex items-center gap-4">
          <button
            onClick={runSimulation}
            disabled={loading}
            className={`
              px-6 py-2 rounded-lg font-medium transition-all
              ${loading 
                ? 'bg-gray-600 cursor-not-allowed' 
                : 'bg-gradient-to-r from-photonic-500 to-quantum-500 hover:from-photonic-400 hover:to-quantum-400 shadow-lg hover:shadow-photonic-500/25'
              }
            `}
          >
            {loading ? 'Simulating...' : 'Run Simulation'}
          </button>
          
          {error && (
            <span className="text-yellow-400 text-sm">
              ⚠ Using demo data (API: {error})
            </span>
          )}
        </div>
      </div>

      {/* Metrics Grid */}
      {result && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <MetricCard
            title="GFLOPS"
            value={result.gflops.toFixed(1)}
            subtitle="Computational throughput"
            color="photonic"
          />
          <MetricCard
            title="TOPS/W"
            value={result.tops_per_watt.toFixed(3)}
            subtitle="Energy efficiency"
            color="quantum"
          />
          <MetricCard
            title="Latency"
            value={`${result.latency_ns.toFixed(1)} ns`}
            subtitle="End-to-end delay"
            color="green"
          />
          <MetricCard
            title="Power"
            value={`${(result.total_power_mw / 1000).toFixed(2)} W`}
            subtitle={`${result.num_mzis} MZIs`}
            color="orange"
          />
        </div>
      )}

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* GFLOPS vs Accuracy */}
        <div className="glass rounded-2xl p-6">
          <h3 className="text-lg font-semibold mb-4 text-photonic-400">
            Noise vs Accuracy Trade-off
          </h3>
          <ResponsiveContainer width="100%" height={300}>
            <AreaChart data={chartData}>
              <defs>
                <linearGradient id="accuracyGradient" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#0ea5e9" stopOpacity={0.8}/>
                  <stop offset="95%" stopColor="#0ea5e9" stopOpacity={0.1}/>
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#333" />
              <XAxis 
                dataKey="noise" 
                stroke="#888"
                tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
                label={{ value: 'Noise σ', position: 'bottom', fill: '#888' }}
              />
              <YAxis 
                stroke="#888"
                domain={[0, 1]}
                tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
                label={{ value: 'Accuracy', angle: -90, position: 'left', fill: '#888' }}
              />
              <Tooltip 
                contentStyle={{ backgroundColor: '#1a1a2e', border: '1px solid #333' }}
                formatter={(value: number) => [`${(value * 100).toFixed(1)}%`, 'Accuracy']}
                labelFormatter={(label) => `Noise: ${(label * 100).toFixed(1)}%`}
              />
              <Area 
                type="monotone" 
                dataKey="accuracy" 
                stroke="#0ea5e9" 
                fill="url(#accuracyGradient)"
                strokeWidth={2}
              />
            </AreaChart>
          </ResponsiveContainer>
        </div>

        {/* TOPS/W Chart */}
        <div className="glass rounded-2xl p-6">
          <h3 className="text-lg font-semibold mb-4 text-quantum-400">
            Energy Efficiency (TOPS/W)
          </h3>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" stroke="#333" />
              <XAxis 
                dataKey="noise" 
                stroke="#888"
                tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
              />
              <YAxis 
                stroke="#888"
                label={{ value: 'TOPS/W', angle: -90, position: 'left', fill: '#888' }}
              />
              <Tooltip 
                contentStyle={{ backgroundColor: '#1a1a2e', border: '1px solid #333' }}
                formatter={(value: number) => [value.toFixed(3), 'TOPS/W']}
              />
              <Line 
                type="monotone" 
                dataKey="topsPerWatt" 
                stroke="#d946ef" 
                strokeWidth={2}
                dot={{ fill: '#d946ef', strokeWidth: 2 }}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Result Details */}
      {result && (
        <div className="glass rounded-2xl p-6">
          <h3 className="text-lg font-semibold mb-4">Simulation Details</h3>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
            <div>
              <span className="text-gray-400">Topology:</span>
              <span className="ml-2 capitalize font-medium">{result.topology}</span>
            </div>
            <div>
              <span className="text-gray-400">Matrix:</span>
              <span className="ml-2 font-medium">{result.matrix_size}×{result.matrix_size}</span>
            </div>
            <div>
              <span className="text-gray-400">Precision:</span>
              <span className="ml-2 font-medium">{result.precision_bits} bits</span>
            </div>
            <div>
              <span className="text-gray-400">Relative Error:</span>
              <span className="ml-2 font-medium">{(result.relative_error * 100).toFixed(2)}%</span>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
