import clsx from 'clsx'

interface ToggleProps<T extends string> {
  label?: string
  options: { value: T; label: string; hint?: string }[]
  value: T
  onChange: (v: T) => void
  className?: string
}

export default function Toggle<T extends string>({
  label,
  options,
  value,
  onChange,
  className,
}: ToggleProps<T>) {
  return (
    <div className={clsx('space-y-1.5', className)}>
      {label && <span className="block text-xs text-zinc-400">{label}</span>}
      <div role="group" aria-label={label} className="inline-flex rounded-md border border-surface-border bg-surface-raised p-0.5">
        {options.map((o) => (
          <button
            key={o.value}
            onClick={() => onChange(o.value)}
            aria-pressed={value === o.value}
            title={o.hint}
            className={clsx(
              'px-3 py-1.5 text-xs rounded transition-colors',
              value === o.value
                ? 'bg-photon-500/20 text-photon-200 ring-1 ring-photon-500/30'
                : 'text-zinc-400 hover:text-zinc-200',
            )}
          >
            {o.label}
          </button>
        ))}
      </div>
    </div>
  )
}
