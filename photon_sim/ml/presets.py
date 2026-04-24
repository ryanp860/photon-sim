"""
Device presets capture realistic parameter sets for published photonic accelerator
designs and common research regimes. Used to bootstrap simulator configuration
without requiring users to know every knob.
"""

from dataclasses import dataclass, asdict, field
from typing import Dict, List, Literal


Topology = Literal["clements", "reck"]


@dataclass(frozen=True)
class DevicePreset:
    """A named snapshot of simulator parameters that models a real or representative device."""

    id: str
    name: str
    summary: str
    citation: str

    noise_stddev: float
    thermal_phase_shift_stddev: float
    precision_bits: int
    optical_loss: float
    coupling_loss: float
    num_wdm_channels: int
    enable_wdm: bool
    topology: Topology
    power_per_mzi_mw: float
    heater_power_per_mzi_mw: float
    modulator_power_per_element_mw: float
    laser_pump_power_mw: float

    tags: List[str] = field(default_factory=list)

    def as_simulator_kwargs(self) -> Dict:
        """Return kwargs suitable for PhotonicMatMul(**kwargs)."""
        return {
            "noise_stddev": self.noise_stddev,
            "thermal_phase_shift_stddev": self.thermal_phase_shift_stddev,
            "precision_bits": self.precision_bits,
            "optical_loss": self.optical_loss,
            "coupling_loss": self.coupling_loss,
            "num_wdm_channels": self.num_wdm_channels,
            "enable_wdm": self.enable_wdm,
            "power_per_mzi_mw": self.power_per_mzi_mw,
        }

    def as_energy_kwargs(self) -> Dict:
        return {
            "heater_power_per_mzi_mw": self.heater_power_per_mzi_mw,
            "modulator_power_per_element_mw": self.modulator_power_per_element_mw,
            "laser_pump_power_mw": self.laser_pump_power_mw,
        }

    def to_dict(self) -> Dict:
        return asdict(self)


# Parameters are illustrative, drawn from public photonic-accelerator literature.
# They are not claims about any specific commercial chip.
DEVICE_PRESETS: Dict[str, DevicePreset] = {
    "ideal": DevicePreset(
        id="ideal",
        name="Ideal Photonic (reference)",
        summary="Noise-free reference device for validating algorithms and upper-bounding accuracy.",
        citation="Theoretical upper bound",
        noise_stddev=0.0,
        thermal_phase_shift_stddev=0.0,
        precision_bits=32,
        optical_loss=0.0,
        coupling_loss=0.0,
        num_wdm_channels=8,
        enable_wdm=True,
        topology="clements",
        power_per_mzi_mw=0.5,
        heater_power_per_mzi_mw=2.0,
        modulator_power_per_element_mw=1.0,
        laser_pump_power_mw=50.0,
        tags=["reference", "noiseless"],
    ),
    "silicon-photonic-research": DevicePreset(
        id="silicon-photonic-research",
        name="Silicon Photonic (research-grade)",
        summary="Representative mid-2020s silicon photonic MZI mesh with thermal tuners and moderate insertion loss.",
        citation="Shen et al. Nat. Photonics 11, 441 (2017); Harris et al., Optica 5 (2018)",
        noise_stddev=0.015,
        thermal_phase_shift_stddev=0.02,
        precision_bits=8,
        optical_loss=0.06,
        coupling_loss=0.03,
        num_wdm_channels=4,
        enable_wdm=True,
        topology="clements",
        power_per_mzi_mw=8.0,
        heater_power_per_mzi_mw=25.0,
        modulator_power_per_element_mw=5.0,
        laser_pump_power_mw=100.0,
        tags=["silicon", "mzi", "balanced"],
    ),
    "aggressive-wdm": DevicePreset(
        id="aggressive-wdm",
        name="Aggressive WDM",
        summary="High channel count WDM device optimized for throughput at the cost of crosstalk.",
        citation="Bangari et al., JSTQE 26 (2020)",
        noise_stddev=0.025,
        thermal_phase_shift_stddev=0.03,
        precision_bits=6,
        optical_loss=0.08,
        coupling_loss=0.04,
        num_wdm_channels=16,
        enable_wdm=True,
        topology="clements",
        power_per_mzi_mw=6.0,
        heater_power_per_mzi_mw=20.0,
        modulator_power_per_element_mw=4.0,
        laser_pump_power_mw=180.0,
        tags=["wdm", "high-throughput"],
    ),
    "low-power-edge": DevicePreset(
        id="low-power-edge",
        name="Low-Power Edge",
        summary="Edge inference profile with reduced laser drive and lower-power heaters; precision trades for efficiency.",
        citation="Ning et al., Nat. Comm. 14 (2023)",
        noise_stddev=0.02,
        thermal_phase_shift_stddev=0.04,
        precision_bits=4,
        optical_loss=0.07,
        coupling_loss=0.03,
        num_wdm_channels=2,
        enable_wdm=True,
        topology="reck",
        power_per_mzi_mw=2.5,
        heater_power_per_mzi_mw=10.0,
        modulator_power_per_element_mw=2.0,
        laser_pump_power_mw=30.0,
        tags=["edge", "efficient"],
    ),
    "cryo-exploration": DevicePreset(
        id="cryo-exploration",
        name="Cryogenic Exploration",
        summary="Forward-looking profile with cryogenic heater suppression and ultra-low noise. Speculative.",
        citation="Speculative design study",
        noise_stddev=0.003,
        thermal_phase_shift_stddev=0.002,
        precision_bits=12,
        optical_loss=0.03,
        coupling_loss=0.015,
        num_wdm_channels=8,
        enable_wdm=True,
        topology="clements",
        power_per_mzi_mw=0.8,
        heater_power_per_mzi_mw=3.0,
        modulator_power_per_element_mw=2.0,
        laser_pump_power_mw=70.0,
        tags=["cryo", "speculative"],
    ),
}


def get_preset(preset_id: str) -> DevicePreset:
    if preset_id not in DEVICE_PRESETS:
        raise KeyError(f"Unknown preset '{preset_id}'. Available: {list(DEVICE_PRESETS)}")
    return DEVICE_PRESETS[preset_id]


def list_presets() -> List[DevicePreset]:
    return list(DEVICE_PRESETS.values())
