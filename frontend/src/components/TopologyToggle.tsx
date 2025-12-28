interface Props {
  value: 'clements' | 'reck'
  onChange: (value: 'clements' | 'reck') => void
}

export default function TopologyToggle({ value, onChange }: Props) {
  return (
    <div className="space-y-2">
      <label className="block text-sm font-medium text-gray-300">
        Mesh Topology
      </label>
      
      <div className="flex rounded-lg bg-gray-800/50 p-1">
        <button
          onClick={() => onChange('clements')}
          className={`
            flex-1 px-4 py-2 rounded-md text-sm font-medium transition-all
            ${value === 'clements'
              ? 'bg-gradient-to-r from-photonic-600 to-photonic-500 text-white shadow-lg'
              : 'text-gray-400 hover:text-white hover:bg-gray-700/50'
            }
          `}
        >
          Clements
        </button>
        <button
          onClick={() => onChange('reck')}
          className={`
            flex-1 px-4 py-2 rounded-md text-sm font-medium transition-all
            ${value === 'reck'
              ? 'bg-gradient-to-r from-quantum-600 to-quantum-500 text-white shadow-lg'
              : 'text-gray-400 hover:text-white hover:bg-gray-700/50'
            }
          `}
        >
          Reck
        </button>
      </div>
      
      <p className="text-xs text-gray-400">
        {value === 'clements' 
          ? 'Rectangular mesh - optimal for modern chips'
          : 'Triangular mesh - classic architecture'
        }
      </p>
    </div>
  )
}
