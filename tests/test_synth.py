import numpy as np
import pytest 
from research_skills.synth import make_data

def test_shapes():
    X, labels = make_data(n=100, d=50, n_anomalies=5)
    assert X.shape == (100, 50) # check if the shape is 100 rows the 50 columns
    assert labels.shape == (100, )

def test_anomaly_count():
    X, labels = make_data(n=100, d=50, n_anomalies=5)
    assert labels.sum() == 5 # this counts our anomaly count, if we ask for 5 anomalies then the sum of these must equal to 5, if it is 4 or sth, then there is a repetition

def test_reproducible():
    x1, l1 = make_data(seed= 42)
    x2, l2 = make_data(seed= 42)

    assert np.array_equal(x1, x2)
    assert np.array_equal(l1, l2) # this means it is true only if every single number matches

def test_different_seeds_differ():
    x1, _ = make_data(seed=0)
    x2, _ = make_data(seed=1)

    assert not np.array_equal (x1,x2) # if we pass a different seed value then the answer should also be different, like this statement should not come to true

def test_only_anomaly_rows_moved():
    x0, l0 = make_data(strength =0.0, seed=3)
    x5, l5 = make_data(strength = 5.0, seed=3)

    normal = l0 == 0

    assert np.array_equal(x0[normal], x5[normal]) # this two normal rows should be untouched by strength
    assert not np.array_equal(x0[~normal], x5[~normal]) # this is for the anomaly rows, these must have changed

def test_too_many_anomalies_raises():
    with pytest.raises(ValueError):
        make_data(n=10, n_anomalies=11) # this must thrown a value error because for 10 rows of data we cant have 11 anomaly rows

def test_negative_strength_raises():
    with pytest.raises(ValueError):
        make_data(strength=-1.0) # this also should throw an error because having negative strength is not possible


    

def test_bad_mode_raises():
    with pytest.raises(ValueError):
        make_data(mode="banana")

def test_independent_rows_moved_by_strength():
    X0, l = make_data(strength=0.0, mode="independent", seed=1)
    X5, _ = make_data(strength=5.0, mode="independent", seed=1)
    moved = np.linalg.norm(X5 - X0, axis=1)
    # how far each row moved
    assert np.allclose(moved[l == 1], 5.0)
    # every anomaly moved exactly 5 (unit tilt x strength 5)
    assert np.allclose(moved[l == 0], 0.0)
    # normal rows didn't move at all
