"""Combine evidence score (Fellegi-Sunter) and citation-neighbour count with logistic regression."""
import math

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ("fs_score", "links")


def feature_matrix(fs_scores, links, floor):
    """Rows [fs_score, links]; a missing FS score (no candidate, None or -inf) becomes floor."""
    def fix(s):
        return floor if s is None or s == float("-inf") or (isinstance(s, float) and math.isnan(s)) else s
    return np.array([[fix(s), float(n)] for s, n in zip(fs_scores, links)])


def floor_from(fs_scores, margin=5.0):
    finite = [s for s in fs_scores if s is not None and s != float("-inf")]
    return min(finite) - margin


def fit(X, is_fake, C=1.0):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
    model.fit(X, np.asarray(is_fake, dtype=int))
    return model


def p_fake(model, X):
    return model.predict_proba(X)[:, 1]


def standardized_coefs(model):
    return dict(zip(FEATURES, model[-1].coef_[0].tolist()))
