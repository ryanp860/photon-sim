from fastapi import APIRouter

from ..schemas import MeshVisualizationRequest, MeshVisualizationResponse
from ..services.mesh_service import build_mesh_graph


router = APIRouter(prefix="/mesh", tags=["mesh"])


@router.post("/visualize", response_model=MeshVisualizationResponse)
async def visualize(req: MeshVisualizationRequest) -> MeshVisualizationResponse:
    return build_mesh_graph(req)
