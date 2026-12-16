import numpy as np
from sklearn.metrics import roc_auc_score

def evaluate(scores, labels):
    m = int(labels.sum()) # this is sort of the orginal answer key with the anomalies already known
    if m == 0:
        raise ValueError("labels has no anomalies, so there is nothing to evaluate")
    flagged = np.argsort(scores)[-m:] # this is the answer that we got from our svd evaluation right, and it sorts them in increasing order, so row 0 is the least sus and row 1 is the most sus
    hits= int(labels[flagged].sum())
    precision_at_m = hits/m  # this is the time that we are checking our findings from the ground value, 1 meaning our accusation is correct
    auc = roc_auc_score(labels, scores)

    return {"precision_at_m": precision_at_m, "auc": auc, "hits": hits, "m": m}