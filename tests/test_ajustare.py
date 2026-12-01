import numpy as np

from src.ajustare import ajustare, calculeaza_suma


class AlegeriFortate:
    def __init__(self, pozitii):
        self.pozitii = pozitii
        self.pas = 0

    def choice(self, candidati):
        k = self.pozitii[self.pas]
        assert k in candidati
        self.pas = self.pas + 1
        return k


def test_figura_2a():
    alpha = np.array([0.3, 0.5, 0.1, 0.1, 0.3, 0.0, 0.9, 0.7, 0.2, 0.1])
    y = np.array([-1, -1, 1, -1, -1, 1, 1, 1, -1, -1])
    rng = AlegeriFortate([2, 6])

    rezultat = ajustare(alpha, y, 1.0, rng)

    asteptat = np.array([0.3, 0.5, 0.0, 0.1, 0.3, 0.0, 0.8, 0.7, 0.2, 0.1])
    assert np.allclose(rezultat, asteptat)


def test_suma_negativa():
    alpha = np.array([0.2, 0.9, 0.8])
    y = np.array([1, -1, -1])
    rng = np.random.default_rng(0)

    rezultat = ajustare(alpha, y, 1.0, rng)

    assert abs(calculeaza_suma(rezultat, y)) < 1e-10
    for valoare in rezultat:
        assert 0 <= valoare <= 1.0


def test_doar_scade_valori():
    rng = np.random.default_rng(1)
    alpha = rng.uniform(0, 1, 50)
    y = rng.choice([-1, 1], 50)

    rezultat = ajustare(alpha, y, 1.0, rng)

    for i in range(len(alpha)):
        assert rezultat[i] <= alpha[i]


def test_cromozom_valid_ramane_neschimbat():
    alpha = np.array([0.4, 0.4, 0.3, 0.3])
    y = np.array([1, -1, 1, -1])
    rng = np.random.default_rng(0)

    rezultat = ajustare(alpha, y, 1.0, rng)

    assert np.allclose(rezultat, alpha)


def test_nu_modifica_vectorul_primit():
    alpha = np.array([0.9, 0.1, 0.2])
    copie = alpha.copy()
    y = np.array([1, -1, -1])
    rng = np.random.default_rng(2)

    ajustare(alpha, y, 1.0, rng)

    assert np.array_equal(alpha, copie)


def test_reproductibil():
    alpha = np.array([0.3, 0.5, 0.1, 0.1, 0.3, 0.0, 0.9, 0.7, 0.2, 0.1])
    y = np.array([-1, -1, 1, -1, -1, 1, 1, 1, -1, -1])

    r1 = ajustare(alpha, y, 1.0, np.random.default_rng(7))
    r2 = ajustare(alpha, y, 1.0, np.random.default_rng(7))

    assert np.array_equal(r1, r2)


def test_multe_cazuri_aleatoare():
    rng = np.random.default_rng(42)
    C = 1.0

    for repetare in range(500):
        y = rng.choice([-1, 1], 20)
        y[0] = 1
        y[1] = -1
        alpha = rng.uniform(0, C, 20)

        rezultat = ajustare(alpha, y, C, rng)

        assert abs(calculeaza_suma(rezultat, y)) < 1e-10
        for valoare in rezultat:
            assert 0 <= valoare <= C
