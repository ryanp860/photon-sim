import { useRef, useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import { Eraser, Shuffle, Sparkles, Target } from 'lucide-react'
import SectionHeader from '../components/ui/SectionHeader'
import Card from '../components/ui/Card'
import Button from '../components/ui/Button'
import Slider from '../components/ui/Slider'
import Metric from '../components/ui/Metric'
import DigitCanvas, { DigitCanvasHandle } from '../components/visualization/DigitCanvas'
import {
  api,
  HealthResponse,
  MnistEvaluateResponse,
  MnistInferenceResponse,
} from '../api/client'
import { fmt } from '../lib/format'

export default function MnistInference() {
  const canvasRef = useRef<DigitCanvasHandle | null>(null)
  const [noise, setNoise] = useState(0.015)
  const [precision, setPrecision] = useState(8)
  const [hwAware, setHwAware] = useState(true)

  const health = useQuery<HealthResponse>({
    queryKey: ['health'],
    queryFn: () => api.get<HealthResponse>('/'),
  })

  const infer = useMutation({
    mutationFn: () => {
      const pixels = canvasRef.current?.getPixels() ?? []
      if (!pixels.some((p) => p > 0)) throw new Error('Draw a digit or load a sample first.')
      return api.post<MnistInferenceResponse>('/mnist/infer', {
        pixels,
        noise_stddev: noise,
        precision_bits: precision,
        use_hardware_aware_weights: hwAware,
      })
    },
  })

  const sample = useMutation({
    mutationFn: () => api.get<{ index: number; label: number; pixels: number[] }>('/mnist/sample'),
    onSuccess: (s) => {
      canvasRef.current?.setFromPixels(s.pixels)
    },
  })

  const evaluate = useMutation({
    mutationFn: () =>
      api.post<MnistEvaluateResponse>('/mnist/evaluate', {
        num_samples: 300,
        noise_stddev: noise,
        precision_bits: precision,
        use_hardware_aware_weights: hwAware,
      }),
  })

  const trained = health.data?.hardware_aware_weights_ready ?? false
  const layers = (hwAware && health.data?.hardware_aware_layer_sizes) || [784, 256, 128, 10]

  const probs = infer.data?.probabilities ?? new Array(10).fill(0)
  const cpuProbs = infer.data?.cpu_probabilities ?? new Array(10).fill(0)

  return (
    <div className="space-y-6">
      <SectionHeader
        title="MNIST Inference"
        description={`Draw a digit (or pull a sample from the MNIST test set) and run a ${layers.join('→')} MLP end-to-end on the simulated photonic backend. The CPU reference runs the same weights with a noise-free matmul.`}
        action={
          <div className="flex items-center gap-2 chip">
            <Sparkles size={11} className={hwAware && trained ? 'text-photon-400' : 'text-zinc-500'} />
            {hwAware && trained ? 'hardware-aware weights' : 'default weights'}
          </div>
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-[320px,1fr] gap-6">
        <div className="space-y-4">
          <Card title="Canvas" subtitle="Draw a digit">
            <div className="flex flex-col items-center gap-4">
              <DigitCanvas ref={canvasRef} size={260} brushSize={22} />
              <div className="flex w-full gap-2">
                <Button
                  variant="ghost"
                  icon={<Eraser size={14} />}
                  onClick={() => canvasRef.current?.clear()}
                  className="flex-1 justify-center"
                >
                  Clear
                </Button>
                <Button
                  variant="ghost"
                  icon={<Shuffle size={14} />}
                  onClick={() => sample.mutate()}
                  loading={sample.isPending}
                  className="flex-1 justify-center"
                >
                  Sample MNIST
                </Button>
              </div>
              <Button
                icon={<Target size={14} />}
                onClick={() => infer.mutate()}
                loading={infer.isPending}
                className="w-full justify-center"
              >
                Infer
              </Button>
            </div>
          </Card>

          <Card title="Inference config">
            <div className="space-y-5">
              <Slider
                label="Noise σ"
                value={noise}
                min={0}
                max={0.1}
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
              <label className="flex items-center justify-between text-sm text-zinc-300">
                <span>Use the model you trained</span>
                <input
                  type="checkbox"
                  checked={hwAware && trained}
                  disabled={!trained}
                  onChange={(e) => setHwAware(e.target.checked)}
                  className="accent-photon-500 w-4 h-4"
                />
              </label>
              {trained && (
                <p className="text-[11px] text-amber-400/80">
                  Likely less accurate than the shipped model (97.8%). Untick to go back.
                </p>
              )}
              {!trained && (
                <p className="text-[11px] text-zinc-500">
                  Nothing has been trained yet, so the shipped weights are used. Train on the
                  Hardware-Aware Training page to enable this.
                </p>
              )}
            </div>
          </Card>
        </div>

        <div className="space-y-4">
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
            <Metric
              label="Photonic prediction"
              value={infer.data ? String(infer.data.predicted_digit) : '—'}
              accent="photon"
              hint={infer.data ? `${fmt.pct(probs[infer.data.predicted_digit])} confidence` : undefined}
            />
            <Metric
              label="CPU prediction"
              value={infer.data ? String(infer.data.cpu_predicted_digit) : '—'}
              accent="zinc"
              hint={infer.data ? `${fmt.pct(cpuProbs[infer.data.cpu_predicted_digit])} confidence` : undefined}
            />
            <Metric
              label="Total variation"
              value={infer.data ? fmt.pct(infer.data.total_variation, 1) : '—'}
              accent="fuchsia"
              hint="distance from the CPU output, 0 to 100%"
            />
            <Metric
              label="Simulation time"
              value={infer.data ? fmt.ms(infer.data.simulation_time_ms) : '—'}
              accent="amber"
              hint={infer.data ? `CPU ${fmt.ms(infer.data.cpu_latency_ms)}` : undefined}
            />
          </div>

          <Card title="Class probabilities" subtitle="Photonic vs CPU softmax">
            <div className="space-y-2">
              {Array.from({ length: 10 }).map((_, d) => (
                <div key={d} className="flex items-center gap-3 text-xs">
                  <span className="w-5 text-right text-mono-tight text-zinc-400">{d}</span>
                  <div className="flex-1 h-4 rounded-full bg-surface-hover overflow-hidden relative">
                    <div
                      className="absolute inset-y-0 left-0 bg-photon-500/80"
                      style={{ width: `${(probs[d] ?? 0) * 100}%` }}
                    />
                    <div
                      className="absolute inset-y-0 left-0 border-l-2 border-fuchsia-400 pointer-events-none"
                      style={{ left: `${(cpuProbs[d] ?? 0) * 100}%`, width: 2 }}
                    />
                  </div>
                  <span className="w-12 text-right text-mono-tight text-zinc-200">{fmt.pct(probs[d] ?? 0, 1)}</span>
                </div>
              ))}
            </div>
            <div className="mt-3 flex items-center gap-4 text-[11px] text-zinc-500">
              <span className="flex items-center gap-1.5">
                <span className="w-3 h-1.5 bg-photon-500 rounded-sm" /> photonic
              </span>
              <span className="flex items-center gap-1.5">
                <span className="w-0.5 h-3 bg-fuchsia-400" /> CPU reference
              </span>
            </div>
          </Card>

          <Card
            title="Full-set accuracy"
            subtitle="Evaluate on the first 300 MNIST test samples"
            action={
              <Button
                variant="ghost"
                loading={evaluate.isPending}
                onClick={() => evaluate.mutate()}
              >
                Run evaluation
              </Button>
            }
          >
            {evaluate.data ? (
              <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-sm">
                <div>
                  <div className="text-[11px] uppercase text-zinc-500">Photonic</div>
                  <div className="text-mono-tight text-photon-300 text-xl">
                    {fmt.pct(evaluate.data.accuracy)}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] uppercase text-zinc-500">CPU ref</div>
                  <div className="text-mono-tight text-zinc-200 text-xl">
                    {fmt.pct(evaluate.data.cpu_accuracy)}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] uppercase text-zinc-500">Δ accuracy</div>
                  <div className="text-mono-tight text-fuchsia-300 text-xl">
                    {fmt.pct(evaluate.data.cpu_accuracy - evaluate.data.accuracy, 2)}
                  </div>
                </div>
                <div>
                  <div className="text-[11px] uppercase text-zinc-500">Simulator speed</div>
                  <div className="text-mono-tight text-emerald-300 text-xl">
                    {fmt.eng(evaluate.data.samples_per_second)}
                    <span className="text-xs text-zinc-500 ml-1">smp/s</span>
                  </div>
                </div>
              </div>
            ) : (
              <p className="text-xs text-zinc-500">
                Click "Run evaluation" to measure aggregate accuracy at the current noise/precision
                settings against the CPU reference.
              </p>
            )}
          </Card>

          {(infer.isError || evaluate.isError) && (
            <Card className="border-red-500/40 bg-red-500/5 text-sm text-red-200">
              {((infer.error ?? evaluate.error) as Error).message}
            </Card>
          )}
        </div>
      </div>
    </div>
  )
}
