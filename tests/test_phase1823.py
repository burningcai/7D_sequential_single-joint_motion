import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from arm7.boxes187 import crossing, project
from arm7.phase1823 import circle_distance, inverse_pairs, run, words
from arm7.sparse1811 import TOLERANCE


@pytest.mark.parametrize("n", [3, 6, 7])
def test_reduced_word_partition(n):
    result = words(n)
    assert result["total"] == n+n*(n-1)+n*(n-1)**2
    assert result["repeated"] == n*(n-1)


def test_projected_hit_enclosure_includes_reversed_and_zero_sweeps():
    box = ((-7., 4.), (-3., 12.))
    for hit in (-9., -3., 0., 5., 15.):
        sampled, (lo, hi) = crossing(0, 1, hit, (2., -1.), box)
        assert sampled == project(hit, (-1., 2.))
        for a, b in product(*(np.linspace(x, y, 31) for x, y in box)):
            assert lo <= project(hit, sorted((a, b))) <= hi


def test_inverse_orbit_never_rejects_a_feasible_pair():
    origins = np.array([[0., 0., 0.], [0., 1., 0.]])
    axes = np.array([[0., 0., 1.], [1., 0., 0.]])
    tcp = np.array([0., 2., 0.])
    # Rotate the distal hinge 90 degrees, then the proximal hinge 90 degrees.
    goal = np.array([-1., 0., 1.])
    assert inverse_pairs(tcp, goal, origins, axes, [(0, 1)]) == 1
    assert inverse_pairs(tcp, goal*8, origins, axes, [(0, 1)]) == 0
    assert inverse_pairs(tcp, goal, origins, axes, [(0, 1)], depth=0) == 1


def test_stationary_orbit_and_tolerance_boundary():
    origin = np.zeros(3)
    z = np.array([0., 0., 1.])
    goal = np.array([TOLERANCE, 0., 1.])
    assert circle_distance(goal, z, origin, z) == TOLERANCE
    assert inverse_pairs(z, goal, np.zeros((2, 3)), np.stack([z, z]), [(0, 1)], depth=3) == 1


def test_frozen_posthoc_audit():
    expected = json.loads(Path("examples/phase1823/summary.json").read_text(encoding="utf8"))
    result = run(2)
    assert result == expected
    c = result["checks"]
    assert c["singles"]+c["pairs"]+c["retained"] == 128*(2*28+21)
    assert c["added_geometry_only"]+c["added_with_contact_only"]+c["added_with_order_cuts"] == 70
    assert c["tight_repeated_3"]+c["tight_repeated_4"] == c["tight_repeated_witness"]
    assert c["tight"] == 344 and c["replayed"] == 377
