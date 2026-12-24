import { ReactNode } from 'react'

interface Props {
  title: string
  description?: string
  action?: ReactNode
}

export default function SectionHeader({ title, description, action }: Props) {
  return (
    <header className="mb-6 flex flex-col items-start gap-4 md:flex-row md:items-end md:justify-between md:gap-6">
      <div>
        <h1 className="text-2xl font-semibold text-zinc-100 tracking-tight">{title}</h1>
        {description && (
          <p className="mt-1 text-sm text-zinc-400 max-w-2xl leading-relaxed">{description}</p>
        )}
      </div>
      {action}
    </header>
  )
}
