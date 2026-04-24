import clsx from 'clsx'

interface MetricProps {
  label: string
  value: string
  unit?: string
  delta?: string
  accent?: 'photon' | 'emerald' | 'amber' | 'fuchsia' | 'zinc'
  hint?: string
}

const ACCENTS: Record<string, string> = {
  photon: 'text-photon-300',
  emerald: 'text-emerald-300',
  amber: 'text-amber-300',
  fuchsia: 'text-fuchsia-300',
  zinc: 'text-zinc-200',
}

export default function Metric({ label, value, unit, delta, accent = 'zinc', hint }: MetricProps) {
  return (
    <div className="card p-4 flex flex-col gap-1">
      <div className="flex items-center justify-between">
        <span className="text-[10px] uppercase tracking-widest text-zinc-500">{label}</span>
        {delta && <span className="text-[11px] text-mono-tight text-zinc-500">{delta}</span>}
      </div>
      <div className="flex items-baseline gap-1">
        <span className={clsx('text-2xl text-mono-tight', ACCENTS[accent])}>{value}</span>
        {unit && <span className="text-xs text-zinc-500">{unit}</span>}
      </div>
      {hint && <p className="text-[11px] text-zinc-500 mt-1">{hint}</p>}
    </div>
  )
}
