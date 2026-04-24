from photon_sim.ml import DEVICE_PRESETS, get_preset, list_presets
from photon_sim.photonic_sim import PhotonicMatMul


def test_presets_are_nonempty():
    assert len(DEVICE_PRESETS) >= 3
    assert all(p.id for p in list_presets())


def test_preset_lookup_raises_on_unknown():
    try:
        get_preset("nonexistent")
    except KeyError:
        return
    raise AssertionError("expected KeyError")


def test_preset_kwargs_build_simulator():
    preset = get_preset("silicon-photonic-research")
    sim = PhotonicMatMul(**preset.as_simulator_kwargs())
    assert sim.noise_stddev == preset.noise_stddev
    assert sim.precision_bits == preset.precision_bits
    assert sim.num_wdm_channels == preset.num_wdm_channels
