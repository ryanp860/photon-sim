interface Props {
  value: number
  onChange: (value: number) => void
}

export default function PrecisionSlider({ value, onChange }: Props) {
  const precisionOptions = [4, 6, 8, 12, 16, 24, 32]
  
  const getLabel = () => {
    if (value <= 4) return 'Very Low'
    if (value <= 8) return 'Low'
    if (value <= 16) return 'Medium'
    if (value <= 24) return 'High'
    return 'Full'
  }
  
  const getColor = () => {
    if (value <= 4) return 'text-red-400'
    if (value <= 8) return 'text-orange-400'
    if (value <= 16) return 'text-yellow-400'
    return 'text-green-400'
  }

  return (
    <div className="space-y-2">
      <div className="flex justify-between items-center">
        <label className="block text-sm font-medium text-gray-300">
          Precision
        </label>
        <span className={`text-sm font-mono ${getColor()}`}>
          {value} bits
        </span>
      </div>
      
      <input
        type="range"
        min="4"
        max="32"
        step="2"
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full"
      />
      
      <div className="flex justify-between text-xs text-gray-500">
        <span>4-bit</span>
        <span>32-bit</span>
      </div>
      
      <p className="text-xs text-gray-400">
        ADC/DAC quantization: {getLabel()} precision
      </p>
    </div>
  )
}
