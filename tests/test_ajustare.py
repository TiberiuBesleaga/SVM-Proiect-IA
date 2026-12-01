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
