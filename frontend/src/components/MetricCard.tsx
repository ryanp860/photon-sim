interface Props {
  title: string
  value: string
  subtitle: string
  color: 'photonic' | 'quantum' | 'green' | 'orange'
}

export default function MetricCard({ title, value, subtitle, color }: Props) {
  const colorClasses = {
    photonic: 'from-photonic-500/20 to-photonic-600/10 border-photonic-500/30',
    quantum: 'from-quantum-500/20 to-quantum-600/10 border-quantum-500/30',
    green: 'from-green-500/20 to-green-600/10 border-green-500/30',
    orange: 'from-orange-500/20 to-orange-600/10 border-orange-500/30'
  }
  
  const textColors = {
    photonic: 'text-photonic-400',
    quantum: 'text-quantum-400',
    green: 'text-green-400',
    orange: 'text-orange-400'
  }

  return (
    <div className={`
      rounded-xl p-4 border
      bg-gradient-to-br ${colorClasses[color]}
      transition-all hover:scale-105
    `}>
      <p className="text-xs text-gray-400 uppercase tracking-wider mb-1">
        {title}
      </p>
      <p className={`text-2xl font-bold ${textColors[color]}`}>
        {value}
      </p>
      <p className="text-xs text-gray-500 mt-1">
        {subtitle}
      </p>
    </div>
  )
}
