import numpy as np
from research_skills.synth import make_data
from research_skills.ae_detect import ae_scores

def test_shape_and_sign():
    X, _ = make_data(n=200, d=50, seed=0)
    s = ae_scores(X, epochs=5)
    assert s.shape == (200,)
    assert (s >= 0).all()

def test_reproducible():
    X, _ = make_data(n=200, d=50, seed=0)
    assert np.allclose(ae_scores(X, epochs=5), ae_scores(X, epochs=5))

def test_cpu_device_matches_default():
    X, _ = make_data(n=200, d=50, seed=0)
    assert np.array_equal(ae_scores(X, epochs=2), ae_scores(X, epochs=2, device="cpu"))


def test_cuda_falls_back_without_gpu():
    import pytest, torch
    if torch.cuda.is_available():
        pytest.skip("GPU present; fallback path not reachable")
    X, _ = make_data(n=200, d=50, seed=0)
    with pytest.warns(UserWarning):
        s = ae_scores(X, epochs=2, device="cuda")
    assert np.array_equal(s, ae_scores(X, epochs=2))
