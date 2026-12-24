import { ButtonHTMLAttributes, ReactNode } from 'react'
import clsx from 'clsx'

interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'ghost' | 'danger'
  loading?: boolean
  icon?: ReactNode
}

const STYLES: Record<string, string> = {
  primary:
    'bg-photon-500 text-white hover:bg-photon-400 disabled:bg-photon-500/30 disabled:text-photon-300/60',
  ghost:
    'bg-surface-raised text-zinc-200 border border-surface-border hover:bg-surface-hover',
  danger: 'bg-red-500/20 text-red-300 border border-red-500/40 hover:bg-red-500/30 disabled:opacity-40 disabled:hover:bg-red-500/20',
}

export default function Button({
  variant = 'primary',
  loading,
  icon,
  children,
  className,
  disabled,
  ...rest
}: ButtonProps) {
  return (
    <button
      disabled={disabled || loading}
      className={clsx(
        'inline-flex items-center gap-2 px-3 py-1.5 rounded-md text-sm font-medium transition-colors disabled:cursor-not-allowed',
        STYLES[variant],
        className,
      )}
      {...rest}
    >
      {loading ? (
        <span className="w-3 h-3 rounded-full border-2 border-current border-t-transparent animate-spin" />
      ) : (
        icon
      )}
      {children}
    </button>
  )
}
