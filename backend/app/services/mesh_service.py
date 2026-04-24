"""
MZI mesh graph builder for the frontend topology visualizer.

Produces a simple node/edge graph with deterministic coordinates so the
frontend can render Clements or Reck meshes as SVG.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from ..schemas import (
    MeshEdge,
    MeshNode,
    MeshVisualizationRequest,
    MeshVisualizationResponse,
)


def _clements_nodes(size: int, rng: np.random.Generator, drift: float) -> List[MeshNode]:
    """Rectangular mesh: alternating even/odd columns of MZIs."""
    nodes: List[MeshNode] = []
    for col in range(size):
        offset = col % 2
        for row in range(offset, size - 1, 2):
            theta = float(np.pi / 4 + rng.normal(0, drift))
            phi = float(np.pi / 8 + rng.normal(0, drift))
            nodes.append(
                MeshNode(
                    id=f"mzi-{col}-{row}",
                    row=row,
                    col=col,
                    theta=theta,
                    phi=phi,
                )
            )
    return nodes


def _reck_nodes(size: int, rng: np.random.Generator, drift: float) -> List[MeshNode]:
    """Triangular mesh."""
    nodes: List[MeshNode] = []
    col = 0
    for base in range(size - 1):
        for row in range(size - 1 - base):
            theta = float(np.pi / 4 + rng.normal(0, drift))
            phi = float(np.pi / 8 + rng.normal(0, drift))
            nodes.append(
                MeshNode(
                    id=f"mzi-{col}-{row}",
                    row=row,
                    col=col,
                    theta=theta,
                    phi=phi,
                )
            )
        col += 1
    return nodes


def _build_edges(nodes: List[MeshNode], size: int, topology: str) -> List[MeshEdge]:
    """Connect each MZI to the next MZI on each of its two optical ports."""
    edges: List[MeshEdge] = []
    by_col: Dict[int, List[MeshNode]] = {}
    for n in nodes:
        by_col.setdefault(n.col, []).append(n)

    cols = sorted(by_col.keys())
    for i, col in enumerate(cols):
        if i + 1 >= len(cols):
            continue
        next_col = cols[i + 1]
        for n in by_col[col]:
            for m in by_col[next_col]:
                if m.row in (n.row - 1, n.row, n.row + 1):
                    edges.append(MeshEdge(from_id=n.id, to_id=m.id))
    return edges


def build_mesh_graph(req: MeshVisualizationRequest) -> MeshVisualizationResponse:
    rng = np.random.default_rng(req.seed)
    if req.topology == "clements":
        nodes = _clements_nodes(req.size, rng, req.thermal_phase_shift_stddev)
        depth = req.size
    else:
        nodes = _reck_nodes(req.size, rng, req.thermal_phase_shift_stddev)
        depth = 2 * req.size - 3 if req.size > 1 else 1

    edges = _build_edges(nodes, req.size, req.topology)
    input_ports = [f"in-{i}" for i in range(req.size)]
    output_ports = [f"out-{i}" for i in range(req.size)]

    return MeshVisualizationResponse(
        topology=req.topology,
        size=req.size,
        nodes=nodes,
        edges=edges,
        input_ports=input_ports,
        output_ports=output_ports,
        num_mzis=len(nodes),
        mesh_depth=depth,
    )
