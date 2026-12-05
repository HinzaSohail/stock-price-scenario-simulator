"""Company graph: Company = node, edge when the correlation of daily log returns is at least a threshold."""
import numpy as np
import pandas as pd


def corr_matrix(returns, min_obs=60):
    """Pearson correlation of returns (rows = days, columns = companies); pairs use days where both are available."""
    df = pd.DataFrame(returns)
    c = df.corr(min_periods=min_obs).to_numpy(dtype=float)
    return np.where(np.isfinite(c), c, 0.0)


def adjacency(corr, threshold):
    """Symmetric 0/1 matrix without self-loops: 1 where corr >= threshold."""
    A = (corr >= threshold).astype(float)
    np.fill_diagonal(A, 0.0)
    return A


def row_normalise(A):
    """Mean aggregation over neighbours (isolated nodes get a zero row, so they only use their own features)."""
    deg = A.sum(axis=1, keepdims=True)
    return np.divide(A, deg, out=np.zeros_like(A), where=deg > 0)


def graph_payload(corr, names, threshold, labels=None):
    A = adjacency(corr, threshold)
    n = len(names)
    edges = [{"source": names[i], "target": names[j], "corr": round(float(corr[i, j]), 4)}
             for i in range(n) for j in range(i + 1, n) if A[i, j] > 0]
    deg = A.sum(axis=1).astype(int)
    return {"threshold": float(threshold),
            "nodes": [{"id": names[i], "name": (labels or {}).get(names[i], names[i]), "degree": int(deg[i])} for i in range(n)],
            "edges": edges, "labels": names, "corr": [[round(float(v), 4) for v in row] for row in corr],
            "n_edges": len(edges), "density": round(len(edges) / max(n * (n - 1) / 2, 1), 4)}
