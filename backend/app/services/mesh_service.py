"""
MZI mesh graph builder for the frontend topology visualizer.

Decomposes a seeded random unitary and lays its MZIs out as a node/edge graph
so the frontend can render Clements or Reck meshes as SVG.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
from scipy.stats import unitary_group

from photon_sim.photonic_sim import PhotonicMatMul

from ..schemas import (
    MeshEdge,
    MeshNode,
    MeshVisualizationRequest,
    MeshVisualizationResponse,
)


def build_mesh_graph(req: MeshVisualizationRequest) -> MeshVisualizationResponse:
    rng = np.random.default_rng(req.seed)
    decomposition = PhotonicMatMul().decompose_unitary(
        unitary_group.rvs(req.size, random_state=rng), req.topology
    )
    d = decomposition["diag_phases"]

    def past_diag(row, theta, phi):
        # Moves the diagonal phases, met before this MZI, to after it (to the outputs)
        return row, theta, phi + d[row + 1] - d[row]

    # (upper waveguide, theta, phi) in the order light meets them, not the order solved.
    # Clements right_params keep the waveguide in the second field, the others in the first.
    if req.topology == "clements":
        mzis = [(col, t, p) for _, col, t, p in decomposition["right_params"]]
        mzis += [past_diag(row, t, p) for row, _, t, p in decomposition["left_params"][::-1]]
    else:
        mzis = [past_diag(row, t, p) for row, _, t, p in decomposition["params"][::-1]]

    nodes: List[MeshNode] = []
    edges: List[MeshEdge] = []
    last: Dict[int, MeshNode] = {}  # latest MZI on each waveguide
    for row, theta, phi in mzis:
        feeders = [last[mode] for mode in (row, row + 1) if mode in last]
        col = max((n.col + 1 for n in feeders), default=0)
        theta, phi = (
            float(angle + rng.normal(0, req.thermal_phase_shift_stddev))
            for angle in (theta, phi)
        )
        node = MeshNode(id=f"mzi-{col}-{row}", row=row, col=col, theta=theta, phi=phi)
        nodes.append(node)
        edges += [
            MeshEdge(from_id=from_id, to_id=node.id)
            for from_id in dict.fromkeys(n.id for n in feeders)
        ]
        last[row] = last[row + 1] = node

    return MeshVisualizationResponse(
        topology=req.topology,
        size=req.size,
        nodes=nodes,
        edges=edges,
        input_ports=[f"in-{i}" for i in range(req.size)],
        output_ports=[f"out-{i}" for i in range(req.size)],
        num_mzis=len(nodes),
        mesh_depth=max(n.col for n in nodes) + 1,
    )
