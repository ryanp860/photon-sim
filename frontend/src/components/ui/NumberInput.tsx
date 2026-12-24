interface Props {
  label: string
  value: number
  onChange: (n: number) => void
  min?: number
  max?: number
  step?: number
  suffix?: string
}

export default function NumberInput({
  label,
  value,
  onChange,
  min,
  max,
  step = 1,
  suffix,
}: Props) {
  // Applied on leaving the field, so a number can be typed digit by digit
  const clamp = (n: number) => Math.min(max ?? Infinity, Math.max(min ?? -Infinity, n))
  return (
    <label className="flex flex-col gap-1 text-xs text-zinc-400">
      {label}
      <div className="flex items-center rounded-md border border-surface-border bg-surface-raised focus-within:ring-1 focus-within:ring-photon-500">
        <input
          type="number"
          min={min}
          max={max}
          step={step}
          value={Number.isFinite(value) ? value : 0}
          onChange={(e) => onChange(Number(e.target.value))}
          onBlur={() => onChange(clamp(value))}
          className="flex-1 bg-transparent px-3 py-1.5 text-sm text-mono-tight text-zinc-100 outline-none"
        />
        {suffix && <span className="pr-2 text-[11px] text-zinc-500">{suffix}</span>}
      </div>
    </label>
  )
}
