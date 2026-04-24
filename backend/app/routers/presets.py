from typing import List

from fastapi import APIRouter, HTTPException

from photon_sim.ml import DEVICE_PRESETS, get_preset, list_presets

from ..schemas import PresetSchema


router = APIRouter(prefix="/presets", tags=["presets"])


def _to_schema(p) -> PresetSchema:
    return PresetSchema(**p.to_dict())


@router.get("", response_model=List[PresetSchema])
async def all_presets() -> List[PresetSchema]:
    return [_to_schema(p) for p in list_presets()]


@router.get("/{preset_id}", response_model=PresetSchema)
async def single_preset(preset_id: str) -> PresetSchema:
    try:
        return _to_schema(get_preset(preset_id))
    except KeyError:
        raise HTTPException(status_code=404, detail=f"preset '{preset_id}' not found")
