import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { GitCompareArrows } from 'lucide-react'
import SectionHeader from '../components/ui/SectionHeader'
import Card from '../components/ui/Card'
import Button from '../components/ui/Button'
import Slider from '../components/ui/Slider'
import Metric from '../components/ui/Metric'
import { api, CalibrationResponse } from '../api/client'
import { fmt } from '../lib/format'

export default function Calibration() {
  const [size, setSize] = useState(32)
  const [probes, setProbes] = useState(256)
  const [noise, setNoise] = useState(0.03)
  const [precision, setPrecision] = useState(8)
  const [ridge, setRidge] = useState(1e-4)

  const run = useMutation({
    mutationFn: () =>
      api.post<CalibrationResponse>('/calibrate', {
        matrix_size: size,
        num_probes: probes,
        noise_stddev: noise,
        precision_bits: precision,
        ridge,
      }),
  })

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Auto-Calibration"
        description="Fit a ridge-regression compensation matrix that corrects the simulator's systematic errors, such as optical and coupling loss. The improvement is reported in dB — a real device would persist the compensation and apply it at inference."
        action={
          <Button
            icon={<GitCompareArrows size={14} />}
            loading={run.isPending}
            onClick={() => run.mutate()}
          >
            Run calibration
          </Button>
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-[340px,1fr] gap-6">
        <Card title="Parameters">
          <div className="space-y-5">
            <Slider
              label="Matrix size"
              value={size}
              min={8}
              max={128}
              step={4}
              onChange={setSize}
              format={(v) => `${v}²`}
            />
            <Slider
              label="Probe count"
              value={probes}
              min={Math.max(size, 32)}
              max={2048}
              step={32}
              onChange={setProbes}
              format={(v) => `${v}`}
            />
            <Slider
              label="Noise σ"
              value={noise}
              min={0}
              max={0.15}
              step={0.001}
              onChange={setNoise}
              format={(v) => v.toFixed(3)}
              accent="amber"
            />
            <Slider
              label="Precision"
              value={precision}
              min={4}
              max={16}
              step={1}
              onChange={setPrecision}
              format={(v) => `${v}-bit`}
              accent="emerald"
            />
            <Slider
              label="Ridge"
              value={ridge}
              min={0}
              max={0.01}
              step={0.0001}
              onChange={setRidge}
              format={(v) => v.toExponential(1)}
            />
          </div>
        </Card>

        <div className="space-y-4">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <Metric
              label="Residual (before)"
              value={run.data ? run.data.residual_before.toExponential(2) : '—'}
              accent="amber"
            />
            <Metric
              label="Residual (after)"
              value={run.data ? run.data.residual_after.toExponential(2) : '—'}
              accent="photon"
            />
            <Metric
              label="Improvement"
              value={run.data ? fmt.num(run.data.improvement_db, 1) : '—'}
              unit="dB"
              accent="emerald"
              hint={run.data ? `×${(Math.pow(10, run.data.improvement_db / 10)).toFixed(1)}` : undefined}
            />
            <Metric
              label="Conditioning"
              value={run.data ? fmt.eng(run.data.condition_number, 2) : '—'}
              accent="fuchsia"
            />
          </div>

          <Card title="What this does" subtitle="Closed-form ridge calibration">
            <p className="text-sm text-zinc-300 leading-relaxed">
              We pick a fixed random weight <span className="text-mono-tight text-photon-300">W ∈ ℝ<sup>N×N</sup></span> and
              inject <span className="text-mono-tight">M</span> random probe vectors through the photonic simulator.
              Comparing the noisy output <span className="text-mono-tight">Y</span> against the ideal
              <span className="text-mono-tight"> W X</span>, we fit a correction
              <span className="text-mono-tight text-photon-300"> C = (W X) Yᵀ (Y Yᵀ + λI)<sup>-1</sup></span> so
              that <span className="text-mono-tight">C Y ≈ W X</span>. The residual reduction
              is measured on the same probes the fit used, so it is an optimistic figure for this
              simulator, not a prediction for real hardware.
            </p>
          </Card>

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
