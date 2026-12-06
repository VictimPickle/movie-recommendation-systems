"""Sparse recommendation kernels and deterministic score fusion."""
import numpy as np
from scipy import sparse
from scipy.stats import rankdata


def divide(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float),
                     where=denominator != 0)


def pearson(matrix: sparse.csr_matrix, indices: np.ndarray, values: np.ndarray):
    """Pearson correlation computed on each user's own co-rated overlap."""
    shared = matrix[:, indices]
    observed = shared.copy()
    observed.data[:] = 1
    count = np.asarray(observed.sum(axis=1)).ravel()
    ones = np.ones(len(values))
    sx = observed @ values
    sy = shared @ ones
    xx = observed @ (values ** 2) - divide(sx ** 2, count)
    yy = shared.power(2) @ ones - divide(sy ** 2, count)
    covariance = shared @ values - divide(sx * sy, count)
    similarity = np.clip(divide(covariance, np.sqrt(np.maximum(xx * yy, 0))), -1, 1)
    similarity[(count < 3) | (xx < 1e-10) | (yy < 1e-10)] = 0
    return similarity, count


def percentile(scores: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    supported = np.isfinite(scores) & eligible
    result = np.zeros(len(scores))
    count = int(supported.sum())
    if count:
        result[supported] = rankdata(scores[supported], method="average") / count
    return result


def mmr(order: np.ndarray, scores: np.ndarray, features: sparse.csr_matrix,
        k: int, strength: float) -> list[int]:
    remaining = order.copy()
    chosen: list[int] = []
    redundancy = np.zeros(len(order))
    while len(remaining) and len(chosen) < k:
        position = int(np.argmax((1 - strength) * scores[remaining] - strength * redundancy))
        item = int(remaining[position])
        chosen.append(item)
        remaining = np.delete(remaining, position)
        redundancy = np.delete(redundancy, position)
        if strength and len(remaining):
            similarity = (features[remaining] @ features[item].T).toarray().ravel()
            redundancy = np.maximum(redundancy, similarity)
    return chosen
