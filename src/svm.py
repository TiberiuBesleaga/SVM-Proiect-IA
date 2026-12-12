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
    kernel: Callable[[np.ndarray, np.ndarray], float],
) -> np.ndarray:
    """
    Prezice etichetele (-1.0 sau +1.0) pentru exemplele din X_nou
    folosind funcția de decizie f(x) = semn(sum(alpha_i * y_i * K(x_i, x)) + b).
    """
    X_eval = np.atleast_2d(X_nou)
    m = X_eval.shape[0]
    tol = 1e-7
    indici_sv = np.where(alpha > tol)[0]

    scoruri = np.full(m, b, dtype=np.float64)
    for j in range(m):
        suma = 0.0
        for i in indici_sv:
            suma += alpha[i] * y_antr[i] * kernel(X_antr[i], X_eval[j])
        scoruri[j] += suma

    return np.where(scoruri >= 0.0, 1.0, -1.0)


def evalueaza(y: np.ndarray, y_pred: np.ndarray) -> tuple[float, np.ndarray]:
    """
    Calculează acuratețea și matricea de confuzie 2x2 în ordinea claselor [-1.0, +1.0]:
    [[TN, FP],
     [FN, TP]]
    """
    acuratete = float(np.mean(y == y_pred))

    tn = int(np.sum((y == -1.0) & (y_pred == -1.0)))
    fp = int(np.sum((y == -1.0) & (y_pred == 1.0)))
    fn = int(np.sum((y == 1.0) & (y_pred == -1.0)))
    tp = int(np.sum((y == 1.0) & (y_pred == 1.0)))

    matrice_confuzie = np.array([[tn, fp], [fn, tp]], dtype=np.int64)
    return acuratete, matrice_confuzie