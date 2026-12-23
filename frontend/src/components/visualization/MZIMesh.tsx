import { useMemo } from 'react'
import type { MeshVisualization } from '../../api/client'

interface Props {
  mesh: MeshVisualization
  height?: number
}

/**
 * Renders an MZI mesh as an SVG. Nodes are placed by their (row, col) slot;
 * phase values drive a subtle hue rotation so per-MZI drift is visible.
 */
export default function MZIMesh({ mesh, height = 420 }: Props) {
  const layout = useMemo(() => {
    const size = mesh.size
    const maxCol = Math.max(...mesh.nodes.map((n) => n.col), 0)
    const width = Math.max(600, (maxCol + 2) * 64)
    const padX = 48
    const padY = 32
    const inner = width - padX * 2
    const innerY = height - padY * 2
    const xFor = (col: number) => padX + (col / Math.max(maxCol, 1)) * inner
    const yFor = (row: number) => padY + ((row + 0.5) / size) * innerY
    return { width, maxCol, xFor, yFor, padX, padY }
  }, [mesh, height])

  const nodeById = useMemo(() => {
    const m = new Map<string, MeshVisualization['nodes'][number]>()
    for (const n of mesh.nodes) m.set(n.id, n)
    return m
  }, [mesh])

  return (
    <div>
      <svg
        viewBox={`0 0 ${layout.width} ${height}`}
        className="w-full h-auto bg-gradient-to-br from-surface-raised to-surface rounded-lg border border-surface-border"
      >
        {/* input/output ports */}
        {mesh.input_ports.map((port, i) => (
          <g key={port}>
            <line
              x1={layout.padX / 2}
              y1={layout.yFor(i)}
              x2={layout.padX - 8}
              y2={layout.yFor(i)}
              stroke="#71717a"
              strokeWidth={1.5}
            />
            <text x={layout.padX / 2 - 4} y={layout.yFor(i) + 3} fontSize={9} fill="#71717a" textAnchor="end">
              {i}
            </text>
          </g>
        ))}
        {mesh.output_ports.map((port, i) => (
          <g key={port}>
            <line
              x1={layout.width - layout.padX + 8}
              y1={layout.yFor(i)}
              x2={layout.width - layout.padX / 2}
              y2={layout.yFor(i)}
              stroke="#71717a"
              strokeWidth={1.5}
            />
            <text x={layout.width - layout.padX / 2 + 4} y={layout.yFor(i) + 3} fontSize={9} fill="#71717a">
              {i}
            </text>
          </g>
        ))}

        {/* edges */}
        {mesh.edges.map((e, i) => {
          const a = nodeById.get(e.from_id)
          const b = nodeById.get(e.to_id)
          if (!a || !b) return null
          return (
            <line
              key={i}
              x1={layout.xFor(a.col) + 10}
              y1={layout.yFor(a.row + 0.5)}
              x2={layout.xFor(b.col) - 10}
              y2={layout.yFor(b.row + 0.5)}
              stroke="#71717a"
              strokeWidth={1}
            />
          )
        })}

        {/* each waveguide's run from its input to its first MZI, and from its last to its output */}
        {mesh.output_ports.map((port, i) => {
          const on = mesh.nodes
            .filter((n) => n.row === i || n.row + 1 === i)
            .sort((a, b) => a.col - b.col)
          if (on.length === 0) return null
          const first = on[0]
          const last = on[on.length - 1]
          return (
            <g key={port} stroke="#71717a" strokeWidth={1}>
              {/* a first or last column MZI already touches its port stub */}
              {first.col > 0 && (
                <line
                  x1={layout.padX - 8}
                  y1={layout.yFor(i)}
                  x2={layout.xFor(first.col) - 10}
                  y2={layout.yFor(first.row + 0.5)}
                />
              )}
              {last.col < layout.maxCol && (
                <line
                  x1={layout.xFor(last.col) + 10}
                  y1={layout.yFor(last.row + 0.5)}
                  x2={layout.width - layout.padX + 8}
                  y2={layout.yFor(i)}
                />
              )}
            </g>
          )
        })}

        {/* nodes */}
        {mesh.nodes.map((n) => {
          const hue = 195 + ((n.theta * 180) / Math.PI) * 0.6
          const sat = 60 + Math.min(30, Math.abs(n.phi) * 40)
          const cx = layout.xFor(n.col)
          // spans the two waveguides it joins
          const top = layout.yFor(n.row)
          const bottom = layout.yFor(n.row + 1)
          const cy = (top + bottom) / 2
          return (
            <g key={n.id}>
              <rect
                x={cx - 10}
                y={top}
                width={20}
                height={bottom - top}
                rx={2}
                fill={`hsl(${hue}, ${sat}%, 55%)`}
                fillOpacity={0.35}
                stroke={`hsl(${hue}, 80%, 65%)`}
                strokeWidth={1}
              />
              <circle cx={cx} cy={cy} r={2} fill={`hsl(${hue}, 80%, 70%)`} />
              <title>
                Waveguides {n.row} and {n.row + 1}, column {n.col}: θ = {n.theta.toFixed(3)}, φ ={' '}
                {n.phi.toFixed(3)}
              </title>
            </g>
          )
        })}
      </svg>
    </div>
  )
}
