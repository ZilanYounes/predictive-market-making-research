"""Chronological estimation and paired date-level summaries."""
from itertools import product

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABELS = np.array([-1, 0, 1])


def fit(x, y):
    if not np.array_equal(np.unique(y), LABELS):
        raise ValueError('The training period does not contain all three price-move classes')
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500, tol=1e-8))
    return model.fit(x, y)


def scores(y, prob):
    truth = y[:, None] == LABELS
    selected = prob[np.arange(len(y)), y + 1]
    result = {
        'n': len(y), 'log_loss': float(-np.log(selected).mean()),
        'brier': float(np.square(prob - truth).sum(axis=1).mean()),
    }
    result['macro_auc'] = (float(roc_auc_score(y, prob, multi_class='ovr', labels=LABELS))
                           if np.array_equal(np.unique(y), LABELS) else None)
    return result


def calibration(y, p):
    bin_ids = np.minimum((p * 10).astype(int), 9)
    result = []
    for bin_id in range(10):
        keep = bin_ids == bin_id
        if keep.any():
            result.append(dict(bin=bin_id, n=int(keep.sum()), forecast=float(p[keep].mean()),
                               frequency=float((y[keep] == 1).mean())))
    return result


def paired_interval(daily, reps, seed, length=2):
    series = np.asarray(daily, dtype=float)
    n = len(series)
    if n < 3 or length < 1:
        raise ValueError('Need at least three dates and a positive block length')
    rng = np.random.default_rng(seed)
    block_starts = rng.integers(0, n, size=(reps, (n + length - 1) // length))
    samples = (block_starts[:, :, None] + np.arange(length)) % n
    averages = series[samples.reshape(reps, -1)[:, :n]].mean(axis=1)
    observed = abs(series.mean())
    sign_means = [abs(np.dot(signs, series) / n) for signs in product([-1, 1], repeat=n)]
    return dict(mean=float(series.mean()), interval=np.quantile(averages, [.025, .975]).tolist(),
                leave_one_out=[float(np.delete(series, i).mean()) for i in range(n)],
                sign_flip_p=float(np.mean(np.asarray(sign_means) >= observed - 1e-15)))


def fee_root(gross_delta, exposure_delta):
    return float(gross_delta / exposure_delta) if abs(exposure_delta) >= 1e-12 else None
