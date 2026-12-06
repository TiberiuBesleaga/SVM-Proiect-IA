from typing import Callable
import numpy as np


def kernel_liniar(a: np.ndarray, b: np.ndarray) -> float:
    """
    Calculează nucleul liniar (produsul scalar) dintre doi vectori a și b.
    """
    return float(np.dot(a, b))


def kernel_rbf(a: np.ndarray, b: np.ndarray, gamma: float = 0.1) -> float:
    """
    Calculează nucleul RBF (Gaussian): exp(-gamma * ||a - b||^2).
    """
    diff = a - b
    dist_patrat = np.dot(diff, diff)
    return float(np.exp(-gamma * dist_patrat))


def matrice_Q(X: np.ndarray, y: np.ndarray, kernel: Callable[[np.ndarray, np.ndarray], float]) -> np.ndarray:
    """
    Construiește matricea simetrică Q de dimensiune (n, n),
    unde Q[i, j] = y[i] * y[j] * kernel(X[i], X[j]).
    """
    n = X.shape[0]
    Q = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(i, n):
            valoare = y[i] * y[j] * kernel(X[i], X[j])
            Q[i, j] = valoare
            Q[j, i] = valoare

    return Q