import { useMemo, useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Play, RotateCcw } from 'lucide-react'
import SectionHeader from '../components/ui/SectionHeader'
import Card from '../components/ui/Card'
import Metric from '../components/ui/Metric'
import Slider from '../components/ui/Slider'
import Toggle from '../components/ui/Toggle'
import Button from '../components/ui/Button'
import {
  api,
  defaultSimulateRequest,
  SimulateRequest,
  SimulateResponse,
  Topology,
} from '../api/client'
import { chartTheme, fmt, tooltipStyle } from '../lib/format'

export default function Simulator() {
  const [cfg, setCfg] = useState<SimulateRequest>(defaultSimulateRequest())
  const [history, setHistory] = useState<Array<SimulateResponse & { ts: number }>>([])

  const run = useMutation({
    mutationFn: (body: SimulateRequest) => api.post<SimulateResponse>('/simulate', body),
    onSuccess: (r) => {
      setHistory((h) => [...h, { ...r, ts: Date.now() }].slice(-30))
    },
  })

  const set = <K extends keyof SimulateRequest>(k: K, v: SimulateRequest[K]) =>
    setCfg((c) => ({ ...c, [k]: v }))

  const trend = useMemo(
    () =>
      history.map((p, i) => ({
        i,
        accuracy: Math.max(0, 1 - p.relative_error),
        topsPerWatt: p.tops_per_watt,
        latency: p.latency_ns,
        noise: p.noise_stddev,
      })),
    [history],
  )

  const powerRows = run.data
    ? Object.entries(run.data.power_breakdown)
        .filter(([k]) => k.endsWith('_mw') && k !== 'total_power_mw')
        .map(([k, v]) => ({
          label: k.replace('_power_mw', '').replace('_mw', ''),
          value: Number(v),
        }))
    : []

  const latencyRows = run.data
    ? Object.entries(run.data.latency_breakdown)
        .filter(([k]) => k.endsWith('_ns') && k !== 'total_latency_ns')
        .map(([k, v]) => ({ label: k.replace('_latency_ns', '').replace('_ns', ''), value: Number(v) }))
    : []

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Simulator"
        description="Configure one photonic matmul. All impairments are applied end-to-end and compared against an ideal CPU result."
        action={
          <div className="flex items-center gap-2">
            <Button
              variant="ghost"
              icon={<RotateCcw size={14} />}
              onClick={() => {
                setCfg(defaultSimulateRequest())
                setHistory([])
              }}
            >
              Reset
            </Button>
            <Button
              icon={<Play size={14} />}
              loading={run.isPending}
              onClick={() => run.mutate(cfg)}
            >
              Run simulation
            </Button>
          </div>
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-[340px,1fr] gap-6">
        {/* Controls */}
        <Card title="Configuration" subtitle="Device & probe parameters">
          <div className="space-y-5">
            <Slider
              label="Matrix size"
              value={cfg.matrix_size}
              min={8}
              max={256}
              step={8}
              onChange={(v) => set('matrix_size', v)}
              format={(v) => `${v}²`}
              accent="photon"
            />
            <Slider
              label="Noise σ (Gaussian)"
              value={cfg.noise_stddev}
              min={0}
              max={0.2}
              step={0.001}
              onChange={(v) => set('noise_stddev', v)}
              format={(v) => v.toFixed(3)}
              accent="amber"
            />
            <Slider
              label="Thermal phase σ"
              value={cfg.thermal_phase_shift_stddev}
              min={0}
              max={0.2}
              step={0.001}
              onChange={(v) => set('thermal_phase_shift_stddev', v)}
              format={(v) => `${v.toFixed(3)} rad`}
              accent="fuchsia"
            />
            <Slider
              label="Precision"
              value={cfg.precision_bits}
              min={4}
              max={32}
              step={2}
              onChange={(v) => set('precision_bits', v)}
              format={(v) => `${v}-bit`}
              accent="emerald"
            />
            <Slider
              label="Optical loss"
              value={cfg.optical_loss}
              min={0}
              max={0.3}
              step={0.005}
              onChange={(v) => set('optical_loss', v)}
              format={(v) => fmt.pct(v)}
            />
            <Slider
              label="WDM channels"
              value={cfg.num_wdm_channels}
              min={1}
              max={16}
              step={1}
              onChange={(v) => set('num_wdm_channels', v)}
              format={(v) => `${v} ch`}
            />
            <Toggle<Topology>
              label="Topology"
              options={[
                { value: 'clements', label: 'Clements', hint: 'Rectangular mesh, depth ≈ N' },
                { value: 'reck', label: 'Reck', hint: 'Triangular mesh, depth ≈ 2N-3' },
              ]}
              value={cfg.topology}
              onChange={(v) => set('topology', v)}
            />
          </div>
        </Card>

        {/* Results */}
        <div className="space-y-6">
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            <Metric
              label="Accuracy"
              value={run.data ? fmt.pct(Math.max(0, 1 - run.data.relative_error)) : '—'}
              hint={run.data ? `rel err ${fmt.pct(run.data.relative_error, 2)}` : undefined}
              accent="photon"
            />
            <Metric
              label="TOPS/W"
              value={run.data ? fmt.num(run.data.tops_per_watt, 3) : '—'}
              hint={run.data ? `${fmt.eng(run.data.tops, 2)} TOPS` : undefined}
              accent="emerald"
            />
            <Metric
              label="Latency"
              value={run.data ? fmt.num(run.data.latency_ns, 1) : '—'}
              unit="ns"
              accent="amber"
            />
            <Metric
              label="Power"
              value={run.data ? fmt.num(run.data.total_power_mw / 1000, 2) : '—'}
              unit="W"
              hint={run.data ? `${run.data.num_mzis} MZIs` : undefined}
              accent="fuchsia"
            />
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <Card title="Recent runs" subtitle="Accuracy across the last 30 simulations">
              <ResponsiveContainer width="100%" height={220}>
                <AreaChart data={trend}>
                  <defs>
                    <linearGradient id="accGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor={chartTheme.primary} stopOpacity={0.4} />
                      <stop offset="100%" stopColor={chartTheme.primary} stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid stroke={chartTheme.grid} vertical={false} />
                  <XAxis dataKey="i" stroke={chartTheme.axis} tick={{ fill: chartTheme.axisLabel, fontSize: 10 }} />
                  <YAxis
                    stroke={chartTheme.axis}
                    tick={{ fill: chartTheme.axisLabel, fontSize: 10 }}
                    domain={[0, 1]}
                    tickFormatter={(v) => fmt.pct(v, 0)}
                  />
                  <Tooltip
                    contentStyle={tooltipStyle}
                    formatter={(v: number, name: string) =>
                      name === 'accuracy' ? [fmt.pct(v), 'accuracy'] : [v.toFixed(3), name]
                    }
                  />
                  <Area
                    type="monotone"
                    dataKey="accuracy"
                    stroke={chartTheme.primary}
                    fill="url(#accGrad)"
                    strokeWidth={1.5}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </Card>

            <Card title="Efficiency trajectory" subtitle="TOPS/W vs run index">
              <ResponsiveContainer width="100%" height={220}>
                <AreaChart data={trend}>
                  <defs>
                    <linearGradient id="effGrad" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor={chartTheme.tertiary} stopOpacity={0.4} />
                      <stop offset="100%" stopColor={chartTheme.tertiary} stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid stroke={chartTheme.grid} vertical={false} />
                  <XAxis dataKey="i" stroke={chartTheme.axis} tick={{ fill: chartTheme.axisLabel, fontSize: 10 }} />
                  <YAxis stroke={chartTheme.axis} tick={{ fill: chartTheme.axisLabel, fontSize: 10 }} />
                  <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => [v.toFixed(3), 'TOPS/W']} />
                  <Area
                    type="monotone"
                    dataKey="topsPerWatt"
                    stroke={chartTheme.tertiary}
                    fill="url(#effGrad)"
                    strokeWidth={1.5}
                  />
                </AreaChart>
              </ResponsiveContainer>
            </Card>
          </div>

          {run.data && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <Card title="Power breakdown" subtitle="Per-component contribution (mW)">
                <ResponsiveContainer width="100%" height={220}>
                  <BarChart data={powerRows} layout="vertical" margin={{ left: 16 }}>
                    <CartesianGrid stroke={chartTheme.grid} horizontal={false} />
                    <XAxis type="number" stroke={chartTheme.axis} tick={{ fill: chartTheme.axisLabel, fontSize: 10 }} />
                    <YAxis
                      type="category"
                      dataKey="label"
                      stroke={chartTheme.axis}
                      tick={{ fill: chartTheme.axisLabel, fontSize: 11 }}
                      width={80}
                    />
                    <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => [fmt.mw(v), 'power']} />
                    <Bar dataKey="value" fill={chartTheme.accent} radius={[0, 3, 3, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </Card>

              <Card title="Latency breakdown" subtitle="Contribution per stage (ns)">
                <ResponsiveContainer width="100%" height={220}>
                  <BarChart data={latencyRows} layout="vertical" margin={{ left: 16 }}>
                    <CartesianGrid stroke={chartTheme.grid} horizontal={false} />
                    <XAxis type="number" stroke={chartTheme.axis} tick={{ fill: chartTheme.axisLabel, fontSize: 10 }} />
                    <YAxis
                      type="category"
                      dataKey="label"
                      stroke={chartTheme.axis}
                      tick={{ fill: chartTheme.axisLabel, fontSize: 11 }}
                      width={80}
                    />
                    <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => [fmt.ns(v), 'latency']} />
                    <Bar dataKey="value" fill={chartTheme.secondary} radius={[0, 3, 3, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </Card>
            </div>
          )}

          {run.data && (
            <Card title="Diagnostics" subtitle="Raw metrics from the most recent run">
              <dl className="grid grid-cols-2 md:grid-cols-4 gap-x-6 gap-y-3 text-sm">
                <div>
                  <dt className="text-[11px] uppercase text-zinc-500">SNR</dt>
                  <dd className="text-mono-tight text-zinc-200">{fmt.num(run.data.snr_db, 1)} dB</dd>
                </div>
                <div>
                  <dt className="text-[11px] uppercase text-zinc-500">Energy / op</dt>
                  <dd className="text-mono-tight text-zinc-200">{fmt.num(run.data.energy_per_op_pj, 3)} pJ</dd>
                </div>
                <div>
                  <dt className="text-[11px] uppercase text-zinc-500">Frobenius err</dt>
                  <dd className="text-mono-tight text-zinc-200">{fmt.eng(run.data.frobenius_error, 2)}</dd>
                </div>
                <div>
                  <dt className="text-[11px] uppercase text-zinc-500">Wall time</dt>
                  <dd className="text-mono-tight text-zinc-200">{fmt.ms(run.data.computation_time_ms)}</dd>
                </div>
              </dl>
            </Card>
          )}

          {run.isError && (
            <Card className="border-red-500/40 bg-red-500/5 text-sm text-red-200">
              {(run.error as Error).message}
            </Card>
          )}
        </div>
      </div>
    </div>
  )
}
