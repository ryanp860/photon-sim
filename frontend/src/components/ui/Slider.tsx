import clsx from 'clsx'

interface SliderProps {
  label: string
  value: number
  min: number
  max: number
  step: number
  onChange: (value: number) => void
  format?: (v: number) => string
  accent?: 'photon' | 'emerald' | 'amber' | 'fuchsia'
}

const ACCENTS: Record<string, string> = {
  photon: 'text-photon-300',
  emerald: 'text-emerald-300',
  amber: 'text-amber-300',
  fuchsia: 'text-fuchsia-300',
}

export default function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  format,
  accent = 'photon',
}: SliderProps) {
  const pct = ((value - min) / (max - min)) * 100
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between">
        <span className="text-xs text-zinc-400">{label}</span>
        <span className={clsx('text-sm text-mono-tight', ACCENTS[accent])}>
          {format ? format(value) : value.toString()}
        </span>
      </div>
      <div className="relative h-4 flex items-center">
        <div className="absolute inset-x-0 h-1 rounded-full bg-surface-hover overflow-hidden">
          <div
            className="h-full bg-gradient-to-r from-photon-600 to-photon-400"
            style={{ width: `${pct}%` }}
          />
        </div>
        <input
          type="range"
          aria-label={label}
          aria-valuetext={format?.(value)}
          min={min}
          max={max}
          step={step}
          value={value}
          onChange={(e) => onChange(Number(e.target.value))}
          className="range-track absolute inset-0"
        />
      </div>
    </div>
  )
}
