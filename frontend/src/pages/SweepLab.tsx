import { useMemo, useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Play } from 'lucide-react'
import SectionHeader from '../components/ui/SectionHeader'
import Card from '../components/ui/Card'
import Button from '../components/ui/Button'
import Toggle from '../components/ui/Toggle'
import NumberInput from '../components/ui/NumberInput'
import { api, SimulateRequest, SweepResponse, defaultSimulateRequest } from '../api/client'
import { chartTheme, fmt, tooltipStyle } from '../lib/format'

type Axis = 'noise' | 'precision' | 'matrix_size' | 'optical_loss'

const PRESETS: Record<Axis, { values: number[]; label: string; format: (v: number) => string }> = {
  noise: {
    values: [0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.12, 0.16, 0.2],
    label: 'Noise σ',
    format: (v) => v.toFixed(3),
  },
  precision: {
    values: [4, 6, 8, 10, 12, 16, 24, 32],
    label: 'Precision (bits)',
    format: (v) => `${v}`,
  },
  matrix_size: {
    values: [16, 32, 64, 96, 128, 192, 256],
    label: 'Matrix size',
    format: (v) => `${v}²`,
  },
  optical_loss: {
    values: [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3],
    label: 'Optical loss',
    format: (v) => fmt.pct(v, 1),
  },
}


export default function SweepLab() {
  const [axis, setAxis] = useState<Axis>('noise')
  const [baseline, setBaseline] = useState<SimulateRequest>(defaultSimulateRequest())
  const [customValues, setCustomValues] = useState<string>(PRESETS.noise.values.join(', '))

  const values = useMemo(() => {
    const parts = customValues
      .split(/[\s,]+/)
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isFinite(n))
    return parts.length > 0 ? parts : PRESETS[axis].values
  }, [customValues, axis])

  const run = useMutation({
    mutationFn: () =>
      api.post<SweepResponse>('/sweep', {
        axis: { variable: axis, values },
        baseline,
      }),
  })

  const chartData = run.data?.points.map((p) => ({
    x: p.variable_value,
    accuracy: p.accuracy,
    topsPerWatt: p.tops_per_watt,
    latency: p.latency_ns,
    absError: p.mean_abs_error,
  })).sort((a, b) => a.x - b.x) ?? []

  const axisPreset = PRESETS[axis]

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Sweep Lab"
        description="Pin a baseline, pick a variable, and plot the full response curve. Each point is a full simulation. Noise, loss and precision change accuracy only; matrix size also changes modelled power and throughput."
        action={
          <Button
            icon={<Play size={14} />}
            loading={run.isPending}
            onClick={() => run.mutate()}
            disabled={values.length < 2}
          >
            Run sweep ({values.length} pts)
          </Button>
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-[340px,1fr] gap-6">
        <Card title="Sweep axis" subtitle="Which dimension to vary">
          <div className="space-y-5">
            <Toggle<Axis>
              label="Variable"
              options={[
                { value: 'noise', label: 'Noise' },
                { value: 'precision', label: 'Precision' },
                { value: 'matrix_size', label: 'Size' },
                { value: 'optical_loss', label: 'Loss' },
              ]}
              value={axis}
              onChange={(v) => {
                if (v === axis) return
                setAxis(v)
                setCustomValues(PRESETS[v].values.join(', '))
                run.reset()
              }}
            />
            <label className="block space-y-1">
              <span className="text-xs text-zinc-400">{axisPreset.label} — values</span>
              <textarea
                value={customValues}
                onChange={(e) => setCustomValues(e.target.value)}
                rows={3}
                className="w-full rounded-md bg-surface-raised border border-surface-border px-3 py-2 text-sm text-mono-tight text-zinc-100 focus:outline-none focus:ring-1 focus:ring-photon-500"
                placeholder="comma or whitespace separated"
              />
              <span className="text-[11px] text-zinc-500">
                Parsed: {values.slice(0, 10).map(axisPreset.format).join(', ')}
                {values.length > 10 ? ` …+${values.length - 10}` : ''}
              </span>
            </label>

            <div className="space-y-3 pt-3 border-t border-surface-border">
              <span className="section-title">Baseline (held fixed)</span>
              <div className="grid grid-cols-2 gap-2">
                <NumberInput
                  label="Matrix"
                  value={baseline.matrix_size}
                  onChange={(v) => setBaseline({ ...baseline, matrix_size: v })}
                  step={8}
                  min={8}
                  max={256}
                />
                <NumberInput
                  label="Precision"
                  value={baseline.precision_bits}
                  onChange={(v) => setBaseline({ ...baseline, precision_bits: v })}
                  step={1}
                  min={4}
                  max={32}
                  suffix="bit"
                />
                <NumberInput
                  label="Noise σ"
                  value={baseline.noise_stddev}
                  onChange={(v) => setBaseline({ ...baseline, noise_stddev: v })}
                  step={0.001}
                  min={0}
                  max={1}
                />
                <NumberInput
                  label="Loss"
                  value={baseline.optical_loss}
                  onChange={(v) => setBaseline({ ...baseline, optical_loss: v })}
                  step={0.005}
                  min={0}
                  max={0.5}
                />
              </div>
              <Toggle
                label="Topology"
                options={[
                  { value: 'clements', label: 'Clements' },
                  { value: 'reck', label: 'Reck' },
                ]}
                value={baseline.topology}
                onChange={(v) => setBaseline({ ...baseline, topology: v as 'clements' | 'reck' })}
              />
            </div>
          </div>
        </Card>

        <div className="space-y-4">
          <Card title="Accuracy vs axis" subtitle="Higher is better">
            <ResponsiveContainer width="100%" height={260}>
              <LineChart data={chartData}>
                <CartesianGrid stroke={chartTheme.grid} vertical={false} />
                <XAxis
                  dataKey="x"
                  type="number"
                  domain={['dataMin', 'dataMax']}
                  stroke={chartTheme.axis}
                  tick={{ fill: chartTheme.axisLabel, fontSize: 11 }}
                  tickFormatter={axisPreset.format}
                  label={{ value: axisPreset.label, position: 'insideBottom', offset: -4, fill: chartTheme.axisLabel, fontSize: 11 }}
                />
                <YAxis
                  stroke={chartTheme.axis}
                  tick={{ fill: chartTheme.axisLabel, fontSize: 11 }}
                  domain={[0, 1]}
                  tickFormatter={(v) => fmt.pct(v, 0)}
                />
                <Tooltip
                  contentStyle={tooltipStyle}
                  formatter={(v: number) => [fmt.pct(v), 'accuracy']}
                  labelFormatter={(v: number) => `${axisPreset.label} = ${axisPreset.format(v)}`}
                />
                <Line
                  type="monotone"
                  dataKey="accuracy"
                  stroke={chartTheme.primary}
                  strokeWidth={2}
                  dot={{ r: 3, fill: chartTheme.primary }}
                />
              </LineChart>
            </ResponsiveContainer>
          </Card>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <Card title="Efficiency" subtitle="TOPS/W">
              <ResponsiveContainer width="100%" height={220}>
                <LineChart data={chartData}>
                  <CartesianGrid stroke={chartTheme.grid} vertical={false} />
                  <XAxis
                    dataKey="x"
                    type="number"
                    domain={['dataMin', 'dataMax']}
                    stroke={chartTheme.axis}
                    tick={{ fill: chartTheme.axisLabel, fontSize: 10 }}
                    tickFormatter={axisPreset.format}
                  />
                  <YAxis stroke={chartTheme.axis} tick={{ fill: chartTheme.axisLabel, fontSize: 10 }} />
                  <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => [v.toFixed(3), 'TOPS/W']} />
                  <Line
                    type="monotone"
                    dataKey="topsPerWatt"
                    stroke={chartTheme.tertiary}
                    strokeWidth={1.5}
                    dot={{ r: 2 }}
                  />
                </LineChart>
              </ResponsiveContainer>
            </Card>
            <Card title="Error growth" subtitle="Mean absolute error">
              <ResponsiveContainer width="100%" height={220}>
                <LineChart data={chartData}>
                  <CartesianGrid stroke={chartTheme.grid} vertical={false} />
                  <XAxis
                    dataKey="x"
                    type="number"
                    domain={['dataMin', 'dataMax']}
                    stroke={chartTheme.axis}
                    tick={{ fill: chartTheme.axisLabel, fontSize: 10 }}
                    tickFormatter={axisPreset.format}
                  />
                  <YAxis stroke={chartTheme.axis} tick={{ fill: chartTheme.axisLabel, fontSize: 10 }} />
                  <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => [v.toFixed(3), 'MAE']} />
                  <Line
                    type="monotone"
                    dataKey="absError"
                    name="Mean absolute error"
                    stroke={chartTheme.accent}
                    strokeWidth={1.5}
                    dot={{ r: 2 }}
                  />
                  <Legend wrapperStyle={{ fontSize: 10, color: chartTheme.axisLabel }} />
                </LineChart>
              </ResponsiveContainer>
            </Card>
          </div>

          {run.data && (
            <Card title="Table" subtitle={`${run.data.points.length} points`}>
              <div className="overflow-auto max-h-72">
                <table className="w-full text-xs text-mono-tight">
                  <thead className="text-zinc-500 border-b border-surface-border">
                    <tr>
                      <th className="text-left px-2 py-2">{axisPreset.label}</th>
                      <th className="text-right px-2 py-2">Accuracy</th>
                      <th className="text-right px-2 py-2">MAE</th>
                      <th className="text-right px-2 py-2">TOPS/W</th>
                      <th className="text-right px-2 py-2">Latency (ns)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {run.data.points.map((p, i) => (
                      <tr key={i} className="border-b border-surface-border/50 text-zinc-300">
                        <td className="px-2 py-1.5">{axisPreset.format(p.variable_value)}</td>
                        <td className="px-2 py-1.5 text-right text-photon-300">{fmt.pct(p.accuracy)}</td>
                        <td className="px-2 py-1.5 text-right">{p.mean_abs_error.toFixed(4)}</td>
                        <td className="px-2 py-1.5 text-right">{p.tops_per_watt.toFixed(3)}</td>
                        <td className="px-2 py-1.5 text-right">{p.latency_ns.toFixed(1)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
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
