import numpy as np
import pytest
from research.gallery import Scenes, correction


def scenes(vehicles, trips, *, missing=False):
    n = len(vehicles)
    return Scenes(
        np.full((n, 188, 126), 0.36, "f"),
        np.full((n, 2), int(not missing), "f"),
        np.ones((n, 3), "f"),
        np.array(vehicles),
        np.array(trips),
        np.zeros(n),
        np.zeros(n),
    )


def test_vehicle_and_trip_exclusion():
    q = scenes([1], [10])
    donors = scenes([1, 2, 3], [11, 10, 12])
    labels = np.zeros_like(donors.scores)
    labels[2] = 1
    result = correction(q, donors, labels)
    labels[:2] = 1
    np.testing.assert_array_equal(result, correction(q, donors, labels))
    assert np.all((result > 0) & (result <= 0.055))
    labels[2] = 255
    assert not correction(q, donors, labels).any()


def test_query_labels_never_needed_and_unknown_is_neutral():
    q = scenes([1], [10])
    donor = scenes([2], [20])
    assert (correction(q, donor, np.zeros_like(donor.scores)) < 0).all()
    with pytest.raises(ValueError):
        correction(q, donor, np.full_like(donor.scores, 2))
    with pytest.raises(ValueError, match="Missing visual descriptor"):
        scenes([1], [10], missing=True)
