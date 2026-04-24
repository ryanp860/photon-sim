from fastapi import APIRouter

from photon_sim.ml import pareto_frontier, sweep_design_space

from ..schemas import ParetoPointSchema, ParetoRequest, ParetoResponse


router = APIRouter(prefix="/pareto", tags=["pareto"])


@router.post("", response_model=ParetoResponse)
async def run_pareto(req: ParetoRequest) -> ParetoResponse:
    points = sweep_design_space(
        noise_levels=req.noise_levels,
        precision_levels=req.precision_levels,
        topologies=req.topologies,
        matrix_sizes=req.matrix_sizes,
        probe_seed=req.seed,
    )
    frontier = pareto_frontier(
        points, objectives=("accuracy", "tops_per_watt"), maximize=(True, True)
    )
    frontier_ids = {id(p) for p in frontier}
    schemas = [ParetoPointSchema(**p.to_dict()) for p in points]
    frontier_indices = [i for i, p in enumerate(points) if id(p) in frontier_ids]
    return ParetoResponse(
        points=schemas,
        frontier_indices=frontier_indices,
        num_evaluated=len(points),
        objectives=["accuracy", "tops_per_watt"],
    )
