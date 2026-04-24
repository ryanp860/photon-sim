import { Link } from 'react-router-dom'
import {
  Activity,
  ArrowUpRight,
  BrainCircuit,
  Gauge,
  Grid3x3,
  Layers,
  Lightbulb,
  ScatterChart,
  Waves,
  Zap,
} from 'lucide-react'
import SectionHeader from '../components/ui/SectionHeader'
import Card from '../components/ui/Card'

const QUICK_LINKS = [
  {
    to: '/simulator',
    icon: Gauge,
    title: 'Run a simulation',
    body: 'Dial in noise, precision, and topology. Observe accuracy, TOPS/W, and latency change in real time.',
  },
  {
    to: '/sweeps',
    icon: Activity,
    title: 'Explore tradeoffs',
    body: 'Sweep a single variable end-to-end and plot accuracy, efficiency, and error curves side by side.',
  },
  {
    to: '/pareto',
    icon: ScatterChart,
    title: 'Find Pareto-optimal configs',
    body: 'Grid the design space and surface non-dominated configurations on the accuracy × efficiency plane.',
  },
  {
    to: '/mnist',
    icon: BrainCircuit,
    title: 'Draw a digit, infer on photonics',
    body: 'Run the network end-to-end on simulated photonic hardware and compare to the CPU reference.',
  },
  {
    to: '/mesh',
    icon: Grid3x3,
    title: 'Inspect the MZI mesh',
    body: 'Interactive topology visualization for Clements and Reck meshes with per-MZI phase values.',
  },
  {
    to: '/training',
    icon: Layers,
    title: 'Hardware-aware training',
    body: 'Train an MLP with simulator-in-the-loop noise injection and deploy the robust weights to the engine.',
  },
]

export default function Overview() {
  return (
    <div className="space-y-10">
      <SectionHeader
        title="Photon-Sim"
        description="A research-grade simulator for photonic AI accelerators. Model real MZI meshes, WDM, optical loss, and thermal drift; then train and deploy noise-aware neural networks — no tape-out required."
        action={
          <div className="flex items-center gap-2 chip">
            <Waves size={12} className="text-photon-400" />
            v0.2.0 — Hardware-aware
          </div>
        }
      />

      {/* Hero */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <Card className="lg:col-span-2 bg-gradient-to-br from-photon-900/40 via-surface-raised/40 to-surface-raised/80 border-photon-700/40 shadow-glow">
          <div className="flex items-start gap-4">
            <div className="rounded-lg bg-photon-500/20 p-3 text-photon-300">
              <Zap size={20} />
            </div>
            <div>
              <h2 className="text-lg font-semibold text-zinc-100">The core tradeoff</h2>
              <p className="mt-2 text-sm leading-relaxed text-zinc-300 max-w-2xl">
                Photonic matmul is fast and energy-efficient, but analog impairments degrade accuracy.
                Photon-Sim lets you sweep noise, precision, and topology and immediately see the impact
                on accuracy, throughput, and TOPS/W — the same design-space exploration that would otherwise
                require optical benches or a tape-out.
              </p>
              <div className="mt-4 flex flex-wrap gap-2">
                <span className="chip"><span className="w-1.5 h-1.5 rounded-full bg-photon-400" /> Clements + Reck meshes</span>
                <span className="chip"><span className="w-1.5 h-1.5 rounded-full bg-emerald-400" /> WDM channels</span>
                <span className="chip"><span className="w-1.5 h-1.5 rounded-full bg-amber-400" /> Thermal drift</span>
                <span className="chip"><span className="w-1.5 h-1.5 rounded-full bg-fuchsia-400" /> Quantization</span>
                <span className="chip"><span className="w-1.5 h-1.5 rounded-full bg-sky-400" /> Energy & latency models</span>
              </div>
            </div>
          </div>
        </Card>
        <Card title="What's simulated" subtitle="Physics-accurate impairments">
          <ul className="space-y-2 text-sm text-zinc-300 leading-relaxed">
            <li className="flex gap-2"><Lightbulb size={14} className="text-photon-400 shrink-0 mt-0.5" /> Mach-Zehnder interferometer transfer matrices</li>
            <li className="flex gap-2"><Lightbulb size={14} className="text-photon-400 shrink-0 mt-0.5" /> Gaussian / shot / phase noise models</li>
            <li className="flex gap-2"><Lightbulb size={14} className="text-photon-400 shrink-0 mt-0.5" /> Per-channel WDM loss and crosstalk</li>
            <li className="flex gap-2"><Lightbulb size={14} className="text-photon-400 shrink-0 mt-0.5" /> ADC/DAC quantization to N bits</li>
            <li className="flex gap-2"><Lightbulb size={14} className="text-photon-400 shrink-0 mt-0.5" /> Latency and TOPS/W estimators</li>
          </ul>
        </Card>
      </div>

      {/* Quick links */}
      <div>
        <h2 className="section-title mb-3">Where to go</h2>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
          {QUICK_LINKS.map(({ to, icon: Icon, title, body }) => (
            <Link
              key={to}
              to={to}
              className="card card-hover p-5 group flex flex-col gap-3"
            >
              <div className="flex items-center justify-between">
                <div className="rounded-md bg-photon-500/10 text-photon-300 p-2 group-hover:bg-photon-500/20 transition-colors">
                  <Icon size={16} />
                </div>
                <ArrowUpRight size={14} className="text-zinc-600 group-hover:text-photon-300 transition-colors" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-zinc-100">{title}</h3>
                <p className="text-xs text-zinc-400 mt-1 leading-relaxed">{body}</p>
              </div>
            </Link>
          ))}
        </div>
      </div>
    </div>
  )
}
