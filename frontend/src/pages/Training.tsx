import { useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Layers, Trash2 } from 'lucide-react'
import SectionHeader from '../components/ui/SectionHeader'
import Card from '../components/ui/Card'
import Button from '../components/ui/Button'
import Slider from '../components/ui/Slider'
import Metric from '../components/ui/Metric'
import NumberInput from '../components/ui/NumberInput'
import { api, HealthResponse, TrainResponse } from '../api/client'
import { chartTheme, fmt, tooltipStyle } from '../lib/format'

export default function Training() {
  const qc = useQueryClient()
  const [epochs, setEpochs] = useState(3)
  const [batchSize, setBatchSize] = useState(128)
  const [lr, setLr] = useState(1e-3)
  const [precision, setPrecision] = useState(8)
  const [noiseStart, setNoiseStart] = useState(0.0)
  const [noiseEnd, setNoiseEnd] = useState(0.02)
  const [trainSamples, setTrainSamples] = useState(4000)
  const [valSamples, setValSamples] = useState(500)

  const train = useMutation({
    mutationFn: () =>
      api.post<TrainResponse>('/train/hardware-aware', {
        layer_sizes: [784, 128, 10],
        precision_bits: precision,
        noise_start: noiseStart,
        noise_end: noiseEnd,
        epochs,
        batch_size: batchSize,
        learning_rate: lr,
        train_samples: trainSamples,
        val_samples: valSamples,
      }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['health'] }),
  })

  const clear = useMutation({
    mutationFn: () => api.del('/train/hardware-aware'),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['health'] }),
  })

  const health = useQuery<HealthResponse>({
    queryKey: ['health'],
    queryFn: () => api.get<HealthResponse>('/'),
  })

  const history = train.data?.history ?? []

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Hardware-Aware Training"
        description="Train a small MLP with the simulator in the forward pass. The noise-injection curriculum ramps σ from 0 to the deploy level so the network trains against analog impairments. Trained weights replace the default set for all MNIST inference."
        action={
          <div className="flex items-center gap-2">
            <Button
              variant="danger"
              icon={<Trash2 size={14} />}
              loading={clear.isPending}
              disabled={!health.data?.hardware_aware_weights_ready}
              onClick={() => clear.mutate()}
            >
              Clear trained weights
            </Button>
            <Button
              icon={<Layers size={14} />}
              loading={train.isPending}
              onClick={() => train.mutate()}
            >
              Train
            </Button>
          </div>
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-[360px,1fr] gap-6">
        <Card title="Training run" subtitle="Keep epochs small: every forward pass runs the simulator.">
          <div className="space-y-5">
            <p className="text-[11px] text-amber-400/80">
              A model trained here is likely less accurate than the shipped model (97.8%). To go
              back, untick “Use the model you trained” on the MNIST page.
            </p>
            <div className="grid grid-cols-2 gap-3">
              <NumberInput label="Epochs" value={epochs} onChange={setEpochs} min={1} max={10} />
              <NumberInput label="Batch size" value={batchSize} onChange={setBatchSize} min={16} max={512} step={16} />
              <NumberInput label="Learning rate" value={lr} onChange={setLr} step={0.0001} min={0} max={0.1} />
              <NumberInput label="Precision" value={precision} onChange={setPrecision} min={4} max={16} step={1} suffix="bit" />
              <NumberInput label="Train samples" value={trainSamples} onChange={setTrainSamples} min={200} max={60000} step={100} />
              <NumberInput label="Val samples" value={valSamples} onChange={setValSamples} min={50} max={10000} step={50} />
            </div>

            <Slider
              label="Noise σ (start)"
              value={noiseStart}
              min={0}
              max={0.1}
              step={0.001}
              onChange={setNoiseStart}
              format={(v) => v.toFixed(3)}
            />
            <Slider
              label="Noise σ (end / deploy)"
              value={noiseEnd}
              min={0}
              max={0.15}
              step={0.001}
              onChange={setNoiseEnd}
              format={(v) => v.toFixed(3)}
              accent="amber"
            />
            <p className="text-[11px] text-zinc-500 leading-relaxed">
              Forward pass uses the photonic simulator with current σ; backward pass flows through
              an ideal matmul (straight-through estimator). This lets the network train against
              stochastic noise.
            </p>
          </div>
        </Card>

        <div className="space-y-4">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <Metric
              label="Final val acc"
              value={train.data ? fmt.pct(train.data.final_val_accuracy) : '—'}
              accent="photon"
            />
            <Metric
              label="Epochs run"
              value={train.data ? String(history.length) : '—'}
              accent="zinc"
            />
            <Metric
              label="Deploy noise"
              value={train.data ? history[history.length - 1]?.sigma.toFixed(3) : '—'}
              accent="amber"
            />
            <Metric
              label="Weights exported"
              value={train.data?.weights_exported ? 'yes' : '—'}
              accent="emerald"
            />
          </div>

          <Card title="Loss & validation" subtitle="Training loss (left axis) and val accuracy (right axis)">
            <ResponsiveContainer width="100%" height={280}>
              <LineChart data={history}>
                <CartesianGrid stroke={chartTheme.grid} vertical={false} />
                <XAxis
                  dataKey="epoch"
                  stroke={chartTheme.axis}
                  tick={{ fill: chartTheme.axisLabel, fontSize: 11 }}
                  label={{ value: 'epoch', position: 'insideBottom', offset: -4, fill: chartTheme.axisLabel, fontSize: 11 }}
                />
                <YAxis
                  yAxisId="loss"
                  stroke={chartTheme.axis}
                  tick={{ fill: chartTheme.axisLabel, fontSize: 10 }}
                />
                <YAxis
                  yAxisId="acc"
                  orientation="right"
                  domain={[0, 1]}
                  tickFormatter={(v) => fmt.pct(v, 0)}
                  stroke={chartTheme.axis}
                  tick={{ fill: chartTheme.axisLabel, fontSize: 10 }}
                />
                <Tooltip contentStyle={tooltipStyle} formatter={(v: number) => Number(v.toPrecision(4))} />
                <Line yAxisId="loss" type="monotone" dataKey="train_loss" name="Train loss" stroke={chartTheme.accent} dot={{ r: 3 }} strokeWidth={1.5} />
                <Line yAxisId="acc" type="monotone" dataKey="val_accuracy" name="Val accuracy" stroke={chartTheme.primary} dot={{ r: 3 }} strokeWidth={1.5} />
              </LineChart>
            </ResponsiveContainer>
          </Card>

          <Card title="Epoch log">
            <div className="overflow-auto max-h-60">
              <table className="w-full text-xs text-mono-tight">
                <thead className="text-zinc-500 border-b border-surface-border">
                  <tr>
                    <th className="text-left px-2 py-2">Epoch</th>
                    <th className="text-right px-2 py-2">σ (noise)</th>
                    <th className="text-right px-2 py-2">Train loss</th>
                    <th className="text-right px-2 py-2">Val accuracy</th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((m) => (
                    <tr key={m.epoch} className="border-b border-surface-border/50 text-zinc-300">
                      <td className="px-2 py-1.5">{m.epoch}</td>
                      <td className="px-2 py-1.5 text-right">{m.sigma.toFixed(3)}</td>
                      <td className="px-2 py-1.5 text-right">{m.train_loss.toFixed(4)}</td>
                      <td className="px-2 py-1.5 text-right text-photon-300">{fmt.pct(m.val_accuracy)}</td>
                    </tr>
                  ))}
                  {history.length === 0 && (
                    <tr>
                      <td colSpan={4} className="text-center text-zinc-500 py-6">
                        Run a training job to populate this log.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </Card>

          {train.isError && (
            <Card className="border-red-500/40 bg-red-500/5 text-sm text-red-200">
              {(train.error as Error).message}
            </Card>
          )}
        </div>
      </div>
    </div>
  )
}
