import { useMemo, useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import {
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from 'recharts'
import { Play, Sparkles } from 'lucide-react'
import SectionHeader from '../components/ui/SectionHeader'
import Card from '../components/ui/Card'
import Button from '../components/ui/Button'
import { api, ParetoResponse } from '../api/client'
import { chartTheme, fmt, tooltipStyle } from '../lib/format'

const DEFAULT_NOISE = '0, 0.005, 0.01, 0.025, 0.05, 0.1'
const DEFAULT_PRECISION = '4, 6, 8, 12, 16'

function parseList<T>(raw: string, cast: (x: string) => T): T[] {
  return raw
    .split(/[\s,]+/)
    .map((s) => cast(s.trim()))
    .filter((v) => Number.isFinite(v as unknown as number))
}

export default function ParetoExplorer() {
  const [noiseRaw, setNoiseRaw] = useState(DEFAULT_NOISE)
  const [precRaw, setPrecRaw] = useState(DEFAULT_PRECISION)
  const [sizesRaw, setSizesRaw] = useState('32, 64, 128')
  const [topologies, setTopologies] = useState<string[]>(['clements', 'reck'])

  const noise = parseList(noiseRaw, Number)
  const prec = parseList(precRaw, (s) => parseInt(s, 10))
  const sizes = parseList(sizesRaw, (s) => parseInt(s, 10))

  const run = useMutation({
    mutationFn: () =>
      api.post<ParetoResponse>('/pareto', {
        noise_levels: noise,
        precision_levels: prec,
        topologies,
        matrix_sizes: sizes,
        seed: 0,
      }),
  })

  const scatter = useMemo(() => {
    if (!run.data) return { pts: [], frontier: [] }
    const pts = run.data.points.map((p, i) => ({
      ...p,
      id: i,
      x: p.tops_per_watt,
      y: p.accuracy,
      z: p.matrix_size,
    }))
    const frontier = pts.filter((p) => p.is_pareto)
    return { pts, frontier }
  }, [run.data])

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Pareto Explorer"
        description="Grid the design space and surface non-dominated configurations on the accuracy × efficiency plane. Each point is a simulated matmul. Noise and precision change accuracy only: modelled TOPS/W depends on matrix size, not on them or on topology."
        action={
          <Button
            icon={<Play size={14} />}
            loading={run.isPending}
            onClick={() => run.mutate()}
            disabled={noise.length === 0 || prec.length === 0 || sizes.length === 0 || topologies.length === 0}
          >
            Run design sweep ({noise.length * prec.length * sizes.length * topologies.length} evals)
          </Button>
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-[340px,1fr] gap-6">
        <Card title="Grid parameters">
          <div className="space-y-4">
            <label className="block space-y-1">
              <span className="text-xs text-zinc-400">Noise σ</span>
              <textarea
                value={noiseRaw}
                onChange={(e) => setNoiseRaw(e.target.value)}
                rows={2}
                className="w-full rounded-md bg-surface-raised border border-surface-border px-3 py-2 text-sm text-mono-tight text-zinc-100 focus:outline-none focus:ring-1 focus:ring-photon-500"
              />
            </label>
            <label className="block space-y-1">
              <span className="text-xs text-zinc-400">Precision bits</span>
              <input
                value={precRaw}
                onChange={(e) => setPrecRaw(e.target.value)}
                className="w-full rounded-md bg-surface-raised border border-surface-border px-3 py-2 text-sm text-mono-tight text-zinc-100 focus:outline-none focus:ring-1 focus:ring-photon-500"
              />
            </label>
            <label className="block space-y-1">
              <span className="text-xs text-zinc-400">Matrix sizes</span>
              <input
                value={sizesRaw}
                onChange={(e) => setSizesRaw(e.target.value)}
                className="w-full rounded-md bg-surface-raised border border-surface-border px-3 py-2 text-sm text-mono-tight text-zinc-100 focus:outline-none focus:ring-1 focus:ring-photon-500"
              />
            </label>
            <div className="space-y-1">
              <span className="text-xs text-zinc-400">Topologies</span>
              <div className="flex gap-2">
                {(['clements', 'reck'] as const).map((t) => (
                  <label key={t} className="inline-flex items-center gap-2 text-sm text-zinc-300">
                    <input
                      type="checkbox"
                      checked={topologies.includes(t)}
                      onChange={(e) =>
                        setTopologies((s) =>
                          e.target.checked ? Array.from(new Set([...s, t])) : s.filter((x) => x !== t),
                        )
                      }
                      className="accent-photon-500"
                    />
                    {t}
                  </label>
                ))}
              </div>
            </div>

            {run.data && (
              <div className="pt-3 border-t border-surface-border space-y-1.5 text-xs text-zinc-400">
                <div className="flex justify-between">
                  <span>Total evaluated</span>
                  <span className="text-mono-tight text-zinc-200">{run.data.num_evaluated}</span>
                </div>
                <div className="flex justify-between">
                  <span>On frontier</span>
                  <span className="text-mono-tight text-photon-300">{run.data.frontier_indices.length}</span>
                </div>
              </div>
            )}
          </div>
        </Card>

        <div className="space-y-4">
          <Card
            title="Accuracy vs TOPS/W"
            subtitle="Marker size = matrix size. Orange = Pareto optimal (non-dominated)"
            action={
              <div className="chip">
                <Sparkles size={11} className="text-amber-400" />
                frontier
              </div>
            }
          >
            <ResponsiveContainer width="100%" height={380}>
              <ScatterChart>
                <CartesianGrid stroke={chartTheme.grid} />
                <XAxis
                  dataKey="x"
                  // Recharts defaults to a category axis: one slot per point, even for equal values
                  type="number"
                  domain={[(min: number) => min * 0.97, (max: number) => max * 1.03]}
                  ticks={[...new Set(scatter.pts.map((p) => p.x))].sort((a, b) => a - b)}
                  tickFormatter={(v: number) => v.toFixed(4)}
                  name="TOPS/W"
                  stroke={chartTheme.axis}
                  tick={{ fill: chartTheme.axisLabel, fontSize: 11 }}
                  label={{ value: 'TOPS/W', position: 'insideBottom', offset: -4, fill: chartTheme.axisLabel, fontSize: 11 }}
                />
                <YAxis
                  dataKey="y"
                  name="Accuracy"
                  domain={[0, 1]}
                  stroke={chartTheme.axis}
                  tick={{ fill: chartTheme.axisLabel, fontSize: 11 }}
                  tickFormatter={(v) => fmt.pct(v, 0)}
                  label={{ value: 'Accuracy', angle: -90, position: 'insideLeft', fill: chartTheme.axisLabel, fontSize: 11 }}
                />
                <ZAxis dataKey="z" name="Matrix size" range={[40, 240]} />
                <Tooltip
                  contentStyle={tooltipStyle}
                  cursor={{ stroke: chartTheme.axisLabel, strokeDasharray: '3 3' }}
                  formatter={(v: number, n: string) => {
                    if (n === 'TOPS/W') return [v.toFixed(4), n]
                    if (n === 'Accuracy') return [fmt.pct(v), n]
                    return [v, n]
                  }}
                  labelFormatter={() => ''}
                />
                <Scatter
                  name="Dominated"
                  data={scatter.pts.filter((p) => !p.is_pareto)}
                  fill={chartTheme.axis}
                  fillOpacity={0.5}
                />
                <Scatter
                  name="Pareto frontier"
                  data={scatter.frontier}
                  fill={chartTheme.accent}
                  stroke={chartTheme.accent}
                  line
                />
                <Legend verticalAlign="top" wrapperStyle={{ fontSize: 11, color: chartTheme.axisLabel }} />
              </ScatterChart>
            </ResponsiveContainer>
          </Card>

          {run.data && (
            <Card title="Pareto configurations" subtitle="Sorted by accuracy">
              <div className="overflow-auto max-h-72">
                <table className="w-full text-xs text-mono-tight">
                  <thead className="text-zinc-500 border-b border-surface-border">
                    <tr>
                      <th className="text-left px-2 py-2">Topology</th>
                      <th className="text-right px-2 py-2">Size</th>
                      <th className="text-right px-2 py-2">Noise σ</th>
                      <th className="text-right px-2 py-2">Bits</th>
                      <th className="text-right px-2 py-2">Accuracy</th>
                      <th className="text-right px-2 py-2">TOPS/W</th>
                      <th className="text-right px-2 py-2">Power (W)</th>
                    </tr>
                  </thead>
                  <tbody>
                    {scatter.frontier
                      .slice()
                      .sort((a, b) => b.accuracy - a.accuracy)
                      .map((p, i) => (
                        <tr key={i} className="border-b border-surface-border/50 text-zinc-300">
                          <td className="px-2 py-1.5 capitalize text-photon-300">{p.topology}</td>
                          <td className="px-2 py-1.5 text-right">{p.matrix_size}</td>
                          <td className="px-2 py-1.5 text-right">{p.noise_stddev.toFixed(3)}</td>
                          <td className="px-2 py-1.5 text-right">{p.precision_bits}</td>
                          <td className="px-2 py-1.5 text-right text-photon-300">{fmt.pct(p.accuracy)}</td>
                          <td className="px-2 py-1.5 text-right text-emerald-300">{p.tops_per_watt.toFixed(3)}</td>
                          <td className="px-2 py-1.5 text-right">{(p.total_power_mw / 1000).toFixed(2)}</td>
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
