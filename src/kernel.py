from typing import Callable
import numpy as np


def kernel_liniar(a: np.ndarray, b: np.ndarray) -> float:
    raise NotImplementedError


def kernel_rbf(a: np.ndarray, b: np.ndarray, gamma: float) -> float:
    raise NotImplementedError


def matrice_Q(X: np.ndarray, y: np.ndarray, kernel: Callable) -> np.ndarray:
    raise NotImplementedError