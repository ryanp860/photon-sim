import { ReactNode } from 'react'
import { NavLink } from 'react-router-dom'
import { useQuery } from '@tanstack/react-query'
import {
  Activity,
  BarChart3,
  BrainCircuit,
  Gauge,
  GitCompareArrows,
  Grid3x3,
  Layers,
  ScatterChart,
  Settings,
  Waves,
} from 'lucide-react'
import clsx from 'clsx'
import { api, HealthResponse } from '../../api/client'

const NAV: Array<{ to: string; label: string; icon: React.ComponentType<{ size?: number }> }> = [
  { to: '/', label: 'Overview', icon: Activity },
  { to: '/simulator', label: 'Simulator', icon: Gauge },
  { to: '/sweeps', label: 'Sweep Lab', icon: BarChart3 },
  { to: '/pareto', label: 'Pareto Explorer', icon: ScatterChart },
  { to: '/mnist', label: 'MNIST Inference', icon: BrainCircuit },
  { to: '/mesh', label: 'Mesh Visualizer', icon: Grid3x3 },
  { to: '/training', label: 'Hardware-Aware Training', icon: Layers },
  { to: '/calibration', label: 'Calibration', icon: GitCompareArrows },
  { to: '/presets', label: 'Device Presets', icon: Settings },
]

function StatusDot({ health }: { health?: HealthResponse }) {
  if (!health) return <span className="w-1.5 h-1.5 rounded-full bg-zinc-600" />
  return (
    <span
      className={clsx(
        'w-1.5 h-1.5 rounded-full animate-pulseGlow',
        health.status === 'ok' ? 'bg-emerald-500' : 'bg-red-500',
      )}
    />
  )
}

export default function Shell({ children }: { children: ReactNode }) {
  const { data: health } = useQuery<HealthResponse>({
    queryKey: ['health'],
    queryFn: () => api.get<HealthResponse>('/'),
    refetchInterval: 15_000,
  })

  return (
    <div className="min-h-screen flex">
      <aside className="w-60 shrink-0 border-r border-surface-border bg-surface/80 backdrop-blur sticky top-0 h-screen">
        <div className="h-14 flex items-center gap-2 px-5 border-b border-surface-border">
          <Waves className="text-photon-400" size={18} />
          <div className="flex flex-col">
            <span className="text-sm font-semibold tracking-tight text-zinc-100">Photon-Sim</span>
            <span className="text-[10px] text-mono-tight text-zinc-500">v{health?.version ?? '…'}</span>
          </div>
        </div>

        <nav className="p-3 space-y-0.5">
          {NAV.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              className={({ isActive }) =>
                clsx(
                  'flex items-center gap-3 rounded-md px-3 py-2 text-sm transition-colors',
                  isActive
                    ? 'bg-photon-500/10 text-photon-300 ring-1 ring-photon-500/30'
                    : 'text-zinc-400 hover:bg-surface-hover hover:text-zinc-200',
                )
              }
            >
              <Icon size={15} />
              {label}
            </NavLink>
          ))}
        </nav>

        <div className="absolute bottom-0 left-0 right-0 border-t border-surface-border p-3 space-y-2 text-[11px] text-mono-tight">
          <div className="flex items-center justify-between text-zinc-400">
            <span>API</span>
            <div className="flex items-center gap-1.5">
              <StatusDot health={health} />
              {health ? health.status : '…'}
            </div>
          </div>
          <div className="flex items-center justify-between text-zinc-500">
            <span>Torch</span>
            <span className={health?.torch_available ? 'text-emerald-400' : 'text-zinc-500'}>
              {health?.torch_available ? 'ready' : 'off'}
            </span>
          </div>
          <div className="flex items-center justify-between text-zinc-500">
            <span>MNIST</span>
            <span className={health?.mnist_ready ? 'text-emerald-400' : 'text-zinc-500'}>
              {health?.mnist_ready ? 'loaded' : 'idle'}
            </span>
          </div>
          <div className="flex items-center justify-between text-zinc-500">
            <span>HW weights</span>
            <span className={health?.hardware_aware_weights_ready ? 'text-photon-400' : 'text-zinc-500'}>
              {health?.hardware_aware_weights_ready ? 'trained' : 'default'}
            </span>
          </div>
        </div>
      </aside>

      <main className="flex-1 min-w-0">
        <div className="max-w-7xl mx-auto px-8 py-8 animate-slideIn">{children}</div>
      </main>
    </div>
  )
}
