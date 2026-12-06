import numpy as np
import pytest

from src.date import esantion, incarca_date
from src.kernel import kernel_liniar, kernel_rbf, matrice_Q
from src.svm import fitness_dual


def test_incarca_date_csv_si_inversare_etichete(tmp_path):
    """
    Verifică citirea dintr-un fișier temporar și conversia etichetelor UCI:
    -1 (phishing în UCI) -> +1.0
     1 (legitim în UCI)  -> -1.0
    """
    fisier_test = tmp_path / "mini_phishing.csv"
    continut = (
        "f1,f2,f3,Result\n"
        "1,-1,0,-1\n"
        "-1,1,1,1\n"
        "0,0,-1,-1\n"
        "1,1,0,1\n"
    )
    fisier_test.write_text(continut, encoding="utf-8")

    X, y = incarca_date(str(fisier_test))

    assert X.shape == (4, 3)
    assert y.shape == (4,)
    assert np.array_equal(y, np.array([1.0, -1.0, 1.0, -1.0]))


def test_esantion_stratificat():
    """
    Verifică păstrarea proporției claselor și reproductibilitatea cu seed fix.
    """
    rng = np.random.default_rng(123)
    X = rng.normal(size=(100, 4))
    # 70% din clasa +1.0 și 30% din clasa -1.0
    y = np.array([1.0] * 70 + [-1.0] * 30)

    X_sub1, y_sub1 = esantion(X, y, n=20, seed=42)
    X_sub2, y_sub2 = esantion(X, y, n=20, seed=42)

    assert X_sub1.shape == (20, 4)
    assert y_sub1.shape == (20,)
    # Exact 14 de +1.0 (70%) și 6 de -1.0 (30%)
    assert np.sum(y_sub1 == 1.0) == 14
    assert np.sum(y_sub1 == -1.0) == 6
    # Același seed produce exact același eșantion
    assert np.array_equal(X_sub1, X_sub2)
    assert np.array_equal(y_sub1, y_sub2)


def test_nuclee_2d():
    """
    Verifică valorile exacte ale nucleelor liniar și RBF pe vectori 2D.
    """
    a = np.array([1.0, 2.0])
    b = np.array([3.0, 4.0])

    # 1*3 + 2*4 = 11.0
    assert np.isclose(kernel_liniar(a, b), 11.0)

    # Distanța pătrată dintre (1, 2) și (3, 4) este (3-1)^2 + (4-2)^2 = 8
    # Cu gamma = 0.5 -> exp(-0.5 * 8) = exp(-4)
    assert np.isclose(kernel_rbf(a, b, gamma=0.5), np.exp(-4.0))
    # Similaritatea unui punct cu el însuși este întotdeauna 1.0
    assert np.isclose(kernel_rbf(a, a, gamma=0.5), 1.0)


def test_matrice_Q_si_fitness_W_pe_6_puncte_2d():
    """
    Set de 6 puncte în 2D, separabile vizual de dreapta x1 + x2 = 0:
      - Clasa +1.0: (2, 2), (3, 2), (2, 3)  -> vector suport: (2, 2)
      - Clasa -1.0: (-2, -2), (-3, -2), (-2, -3) -> vector suport: (-2, -2)
    """
    X = np.array([
        [2.0, 2.0],    # index 0: vector suport +1
        [3.0, 2.0],    # index 1: punct interior +1
        [2.0, 3.0],    # index 2: punct interior +1
        [-2.0, -2.0],  # index 3: vector suport -1
        [-3.0, -2.0],  # index 4: punct interior -1
        [-2.0, -3.0],  # index 5: punct interior -1
    ])
    y = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])

    Q = matrice_Q(X, y, kernel_liniar)

    assert Q.shape == (6, 6)
    assert np.allclose(Q, Q.T)
    # Q[0, 0] = (+1)*(+1)*(2*2 + 2*2) = 8.0
    assert np.isclose(Q[0, 0], 8.0)
    # Q[0, 3] = (+1)*(-1)*(2*(-2) + 2*(-2)) = +8.0
    assert np.isclose(Q[0, 3], 8.0)

    # Soluția optimă teoretică: alpha_0 = alpha_3 = 1/16 = 0.0625, restul 0
    alpha_optim = np.array([0.0625, 0.0, 0.0, 0.0625, 0.0, 0.0])
    w_optim = fitness_dual(alpha_optim, Q)
    assert np.isclose(w_optim, 0.0625)

    # O soluție suboptimală care folosește punctele depărtate (3, 2) și (-3, -2)
    # trebuie să aibă un W(alpha) strict mai mic decât optimul
    alpha_suboptim = np.array([0.0, 0.0625, 0.0, 0.0, 0.0625, 0.0])
    w_suboptim = fitness_dual(alpha_suboptim, Q)
    assert w_suboptim < w_optim