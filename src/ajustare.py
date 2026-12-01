import numpy as np

TOLERANTA = 1e-10


def calculeaza_suma(a, y):
    suma = 0.0
    for i in range(len(a)):
        suma = suma + a[i] * y[i]
    return suma


def ajustare(alpha, y,C , rng):
    a = alpha.copy()
    s = calculeaza_suma(a, y)

    while abs(s) > TOLERANTA:
        if s > 0:
            clasa = 1
        else:
            clasa = -1

        candidati = []
        for i in range(len(a)):
            if y[i] == clasa and a[i] > 0:
                candidati.append(i)

        k = rng.choice(candidati)

        if a[k] > abs(s):
            a[k] = a[k] - abs(s)
        else:
            a[k] = 0.0

        s = calculeaza_suma(a, y)

    return a
