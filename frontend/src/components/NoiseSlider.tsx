interface Props {
  value: number
  onChange: (value: number) => void
}

export default function NoiseSlider({ value, onChange }: Props) {
  // Map value to color intensity
  const getColor = () => {
    if (value < 0.02) return 'text-green-400'
    if (value < 0.05) return 'text-yellow-400'
    if (value < 0.1) return 'text-orange-400'
    return 'text-red-400'
  }

  return (
    <div className="space-y-2">
      <div className="flex justify-between items-center">
        <label className="block text-sm font-medium text-gray-300">
          Hardware Noise (σ)
        </label>
        <span className={`text-sm font-mono ${getColor()}`}>
          {value.toFixed(3)}
        </span>
      </div>
      
      <input
        type="range"
        min="0"
        max="0.5"
        step="0.005"
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full"
      />
      
      <div className="flex justify-between text-xs text-gray-500">
        <span>Clean</span>
        <span>Noisy</span>
      </div>
      
      <p className="text-xs text-gray-400">
        Models thermal noise, shot noise, and phase drift
      </p>
    </div>
  )
}
