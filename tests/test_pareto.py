import numpy as np

from photon_sim.ml import ParetoPoint, pareto_frontier, sweep_design_space


def test_sweep_design_space_populates_all_combos():
    pts = sweep_design_space(
        noise_levels=[0.0, 0.05],
        precision_levels=[8, 16],
        topologies=("clements",),
        matrix_sizes=(16,),
        probe_seed=0,
    )
    assert len(pts) == 4
    for p in pts:
        assert 0.0 <= p.accuracy <= 1.0
        assert p.total_power_mw > 0
        assert p.latency_ns > 0


def test_pareto_frontier_marks_non_dominated():
    # Construct a set where the optimum is obvious
    pts = [
        ParetoPoint(0, 16, "clements", 32, accuracy=0.99, relative_error=0.01,
                   mean_abs_error=0.01, gflops=1, tops=1, tops_per_watt=10.0,
                   total_power_mw=1, latency_ns=1, num_mzis=1),
        ParetoPoint(0.1, 8, "reck", 32, accuracy=0.7, relative_error=0.3,
                   mean_abs_error=0.3, gflops=1, tops=1, tops_per_watt=2.0,
                   total_power_mw=1, latency_ns=1, num_mzis=1),
        ParetoPoint(0.05, 8, "clements", 32, accuracy=0.85, relative_error=0.15,
                   mean_abs_error=0.15, gflops=1, tops=1, tops_per_watt=15.0,
                   total_power_mw=1, latency_ns=1, num_mzis=1),
    ]
    frontier = pareto_frontier(pts, objectives=("accuracy", "tops_per_watt"),
                                maximize=(True, True))
    # The middle point has low accuracy AND low efficiency — dominated.
    ids = {(p.noise_stddev, p.precision_bits) for p in frontier}
    assert (0.1, 8) not in ids
    assert (0, 16) in ids
    assert (0.05, 8) in ids


def test_empty_frontier_on_empty_input():
    assert pareto_frontier([]) == []
