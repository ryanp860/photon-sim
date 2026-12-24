import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { Network } from 'lucide-react'
import SectionHeader from '../components/ui/SectionHeader'
import Card from '../components/ui/Card'
import Button from '../components/ui/Button'
import Slider from '../components/ui/Slider'
import Toggle from '../components/ui/Toggle'
import MZIMesh from '../components/visualization/MZIMesh'
import { api, MeshVisualization, Topology } from '../api/client'

export default function MeshVisualizer() {
  const [size, setSize] = useState(8)
  const [topology, setTopology] = useState<Topology>('clements')
  const [drift, setDrift] = useState(0.0)
  const [seed, setSeed] = useState(0)

  const viz = useMutation({
    mutationFn: () =>
      api.post<MeshVisualization>('/mesh/visualize', {
        size,
        topology,
        thermal_phase_shift_stddev: drift,
        seed,
      }),
  })

  return (
    <div className="space-y-6">
      <SectionHeader
        title="MZI Mesh Visualizer"
        description="Decompose a random N×N unitary (picked by the seed) into its Clements or Reck MZI mesh, drawn without the single-mode output phase shifters. Thermal drift perturbs each MZI's phase settings."
        action={
          <Button
            icon={<Network size={14} />}
            loading={viz.isPending}
            onClick={() => viz.mutate()}
          >
            Render mesh
          </Button>
        }
      />

      <div className="grid grid-cols-1 lg:grid-cols-[300px,1fr] gap-6">
        <Card title="Parameters">
          <div className="space-y-5">
            <Slider
              label="Mesh size N"
              value={size}
              min={2}
              max={24}
              step={1}
              onChange={setSize}
              format={(v) => `${v}×${v}`}
            />
            <Toggle<Topology>
              label="Topology"
              options={[
                { value: 'clements', label: 'Clements' },
                { value: 'reck', label: 'Reck' },
              ]}
              value={topology}
              onChange={setTopology}
            />
            <Slider
              label="Thermal drift σ"
              value={drift}
              min={0}
              max={0.3}
              step={0.005}
              onChange={setDrift}
              format={(v) => v.toFixed(3)}
              accent="amber"
            />
            <Slider
              label="Seed"
              value={seed}
              min={0}
              max={99}
              step={1}
              onChange={setSeed}
              format={(v) => `${v}`}
            />
            {viz.data && (
              <div className="pt-4 border-t border-surface-border text-xs text-zinc-400 space-y-1.5">
                <div className="flex justify-between">
                  <span>Topology</span>
                  <span className="capitalize text-zinc-200">{viz.data.topology}</span>
                </div>
                <div className="flex justify-between">
                  <span>MZI count</span>
                  <span className="text-mono-tight text-zinc-200">{viz.data.num_mzis}</span>
                </div>
                <div className="flex justify-between">
                  <span>Mesh depth</span>
                  <span className="text-mono-tight text-zinc-200">{viz.data.mesh_depth}</span>
                </div>
                <div className="flex justify-between">
                  <span>Theoretical N(N-1)/2</span>
                  <span className="text-mono-tight text-zinc-200">{(viz.data.size * (viz.data.size - 1)) / 2}</span>
                </div>
              </div>
            )}
          </div>
        </Card>

        <Card title="Layout" subtitle={viz.data ? `${viz.data.num_mzis} MZIs, depth ${viz.data.mesh_depth}` : 'Configure and render'}>
          {viz.data ? (
            <MZIMesh mesh={viz.data} height={480} />
          ) : (
            <div className="h-[480px] grid place-items-center text-xs text-zinc-500">
              Click "Render mesh" to build the graph.
            </div>
          )}
        </Card>
      </div>
    </div>
  )
}
