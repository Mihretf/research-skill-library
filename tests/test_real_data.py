# tests/test_real_data.py
# Downloads Optdigits (about 2.5 MB) on first run, then uses the cached copy.
import pytest
from research_skills.real_data import load_adbench


def test_optdigits_shape_and_anomaly_rate():
    X, y = load_adbench("optdigits")
    assert X.shape == (5216, 64)
    assert y.shape == (5216,)
    assert set(y.tolist()) <= {0, 1}
    assert y.mean() == pytest.approx(0.029, abs=0.002)


def test_unknown_name_raises():
    with pytest.raises(ValueError):
        load_adbench("not_a_dataset")
