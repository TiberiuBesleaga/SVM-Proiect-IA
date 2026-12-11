from typing import Callable
import numpy as np


def fitness_dual(alpha: np.ndarray, Q: np.ndarray) -> float:
    """
    Calculează funcția obiectiv duală SVM (de maximizat):
    W(alpha) = sum(alpha) - 0.5 * alpha^T * Q * alpha
    """
    termen_liniar = np.sum(alpha)
    termen_patratic = 0.5 * np.dot(alpha, Q @ alpha)
    return float(termen_liniar - termen_patratic)


def calculeaza_b(
    alpha: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    C: float,
    kernel: Callable[[np.ndarray, np.ndarray], float],
    varianta: str = "standard",
) -> float:
    """
    Calculează pragul b în două variante:
    - "standard": media pe vectorii suport liberi (0 < alpha_i < C)
    - "articol": media pe toate exemplele din antrenare (ecuația 15 din articol)
    """
    if varianta not in ("standard", "articol"):
        raise ValueError(f"Variantă necunoscută pentru b: '{varianta}'. Folosește 'standard' sau 'articol'.")

    n = X.shape[0]
    tol = 1e-7
    indici_activi = np.where(alpha > tol)[0]

    if len(indici_activi) == 0:
        return 0.0

    b_per_exemplu = np.zeros(n, dtype=np.float64)
    for j in range(n):
        suma_k = 0.0
        for i in indici_activi:
            suma_k += alpha[i] * y[i] * kernel(X[i], X[j])
        b_per_exemplu[j] = y[j] - suma_k

    if varianta == "articol":
        return float(np.mean(b_per_exemplu))

    # varianta == "standard": doar vectorii suport cu 0 < alpha < C
    masca_liberi = (alpha > tol) & (alpha < C - tol)
    if np.any(masca_liberi):
        return float(np.mean(b_per_exemplu[masca_liberi]))

    # Fallback dacă toți vectorii suport sunt la limita superioară C
    return float(np.mean(b_per_exemplu[indici_activi]))


def prezice(
    alpha: np.ndarray,
    b: float,
    X_antr: np.ndarray,
    y_antr: np.ndarray,
    X_nou: np.ndarray,
    kernel: Callable,
) -> np.ndarray:
    raise NotImplementedError


def evalueaza(y: np.ndarray, y_pred: np.ndarray) -> tuple[float, np.ndarray]:
    raise NotImplementedError