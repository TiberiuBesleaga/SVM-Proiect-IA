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
    kernel: Callable,
    varianta: str = "standard",
) -> float:
    raise NotImplementedError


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