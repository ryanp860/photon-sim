from photon_sim.ml import calibrate_mesh
from photon_sim.photonic_sim import PhotonicMatMul


def test_calibration_reduces_residual():
    sim = PhotonicMatMul(noise_stddev=0.05, precision_bits=8)
    report = calibrate_mesh(sim, size=16, num_probes=128, seed=0)
    assert report.residual_after <= report.residual_before
    # At this noise the compensation should buy something, even if modest.
    assert report.improvement_db > -1.0


def test_calibration_requires_enough_probes():
    sim = PhotonicMatMul(noise_stddev=0.01)
    try:
        calibrate_mesh(sim, size=16, num_probes=4)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
