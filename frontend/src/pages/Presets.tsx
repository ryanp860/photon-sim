import { useQuery } from '@tanstack/react-query'
import { BookMarked, ExternalLink } from 'lucide-react'
import SectionHeader from '../components/ui/SectionHeader'
import Card from '../components/ui/Card'
import { api, DevicePreset } from '../api/client'
import { fmt } from '../lib/format'

export default function Presets() {
  const { data, isLoading, error } = useQuery<DevicePreset[]>({
    queryKey: ['presets'],
    queryFn: () => api.get<DevicePreset[]>('/presets'),
  })

  return (
    <div className="space-y-6">
      <SectionHeader
        title="Device Presets"
        description="Curated parameter bundles drawn from published photonic-accelerator designs and representative research regimes. Use them as starting points for simulation or Pareto search."
      />

      {isLoading && <Card>Loading presets…</Card>}
      {error && (
        <Card className="border-red-500/40 bg-red-500/5 text-sm text-red-200">
          {(error as Error).message}
        </Card>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        {data?.map((p) => (
          <Card key={p.id} className="flex flex-col gap-4">
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="flex items-center gap-2">
                  <BookMarked size={14} className="text-photon-400" />
                  <h3 className="text-sm font-semibold text-zinc-100">{p.name}</h3>
                </div>
                <p className="mt-2 text-sm text-zinc-400 leading-relaxed">{p.summary}</p>
              </div>
              <div className="flex flex-col items-end gap-1">
                {p.tags.map((t) => (
                  <span key={t} className="chip">
                    {t}
                  </span>
                ))}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-x-6 gap-y-2 text-xs text-mono-tight">
              <div className="flex justify-between text-zinc-400">
                <span>Topology</span>
                <span className="text-zinc-200 capitalize">{p.topology}</span>
              </div>
              <div className="flex justify-between text-zinc-400">
                <span>Noise σ</span>
                <span className="text-zinc-200">{p.noise_stddev.toFixed(3)}</span>
              </div>
              <div className="flex justify-between text-zinc-400">
                <span>Precision</span>
                <span className="text-zinc-200">{p.precision_bits}-bit</span>
              </div>
              <div className="flex justify-between text-zinc-400">
                <span>WDM</span>
                <span className="text-zinc-200">{p.num_wdm_channels} ch</span>
              </div>
              <div className="flex justify-between text-zinc-400">
                <span>Optical loss</span>
                <span className="text-zinc-200">{fmt.pct(p.optical_loss, 1)}</span>
              </div>
              <div className="flex justify-between text-zinc-400">
                <span>Coupling loss</span>
                <span className="text-zinc-200">{fmt.pct(p.coupling_loss, 1)}</span>
              </div>
              <div className="flex justify-between text-zinc-400">
                <span>Thermal σ</span>
                <span className="text-zinc-200">{p.thermal_phase_shift_stddev.toFixed(3)}</span>
              </div>
              <div className="flex justify-between text-zinc-400">
                <span>Power / MZI</span>
                <span className="text-zinc-200">{p.power_per_mzi_mw.toFixed(1)} mW</span>
              </div>
            </div>

            <p className="text-[11px] text-zinc-500 flex items-center gap-1.5 border-t border-surface-border pt-3">
              <ExternalLink size={11} /> {p.citation}
            </p>
          </Card>
        ))}
      </div>
    </div>
  )
}
