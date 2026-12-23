import pytest

from photon_sim.benchmark import EnergyModel, SpeedModel


def test_throughput_and_energy_by_hand():
    # N = 4: 2 * 4**2 = 32 operations per vector, one vector per 2 ns = 16 GOPS.
    # Power: 6 MZIs x 25 + laser 100 + 4 x (25 ADC + 25 DAC + 5 mod + 2 det) + 50 = 528 mW.
    speed = SpeedModel().calculate_tops_per_watt(4, EnergyModel())
    assert speed["tops"] == pytest.approx(0.016)
    assert speed["total_power_mw"] == 528
    assert speed["tops_per_watt"] == pytest.approx(0.016 / 0.528)
    assert speed["energy_per_op_pj"] == pytest.approx(33.0)
