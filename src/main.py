"""Programul principal: SVM antrenat cu algoritmul evolutiv din curs.

Pașii: date -> matricea Q -> problema SVM (o genă pentru fiecare exemplu,
domeniu [0, C], fitness W(alpha), reparare = ajustarea din secțiunea V.C)
-> algoritmul evolutiv -> pragul b -> rezultate pe mulțimea de antrenare.

Funcțiile lui A și B sunt folosite doar prin INTERFETE.md.

Rulare, din rădăcina proiectului:
    python -m src.main                  # eșantionul de phishing
    python -m src.main --demo           # cele 6 puncte 2D din testele lui A
    python -m src.main --help           # toți parametrii
"""

import argparse
from pathlib import Path

import numpy as np

from src.ajustare import ajustare
from src.algoritm_evolutiv import Parametri, Problema, algoritm_evolutiv
from src.date import esantion, incarca_date
from src.kernel import kernel_liniar, kernel_rbf, matrice_Q
from src.svm import calculeaza_b, evalueaza, fitness_dual, prezice

RADACINA = Path(__file__).resolve().parent.parent
CALE_DATE = RADACINA / "data" / "Training Dataset.arff"

# Un alpha mai mare decât acest prag înseamnă vector suport
# (aceeași toleranță ca în svm.py al lui A).
PRAG_VECTOR_SUPORT = 1e-7


def date_mici():
    """Cele 6 puncte 2D din testele lui A, separabile de dreapta x1 + x2 = 0."""
    X = np.array([
        [2.0, 2.0], [3.0, 2.0], [2.0, 3.0],
        [-2.0, -2.0], [-3.0, -2.0], [-2.0, -3.0],
    ])
    y = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
    return X, y


def alege_kernel(nume, gamma):
    if nume == "liniar":
        return kernel_liniar
    if nume == "rbf":
        return lambda a, b: kernel_rbf(a, b, gamma)
    raise ValueError(f"Kernel necunoscut: {nume}")


def antreneaza(X, y, C, kernel, parametri, seed, varianta_b="articol"):
    """Antrenează SVM-ul cu algoritmul evolutiv.

    Întoarce alpha, b, istoricul fitness-ului și W(alpha).
    """
    Q = matrice_Q(X, y, kernel)

    problema = Problema(
        functie_adaptare=lambda alpha: fitness_dual(alpha, Q),
        numar_gene=len(y),
        domeniu=(0.0, C),
        # B apelează reparare(valori, rng); ajustarea are nevoie și de y și C.
        reparare=lambda alpha, rng: ajustare(alpha, y, C, rng),
    )

    cel_mai_bun, istoric = algoritm_evolutiv(problema, parametri, seed)
    alpha = cel_mai_bun.valori
    b = calculeaza_b(alpha, X, y, C, kernel, varianta_b)
    return alpha, b, istoric, fitness_dual(alpha, Q)


def afiseaza_rezultate(y, y_pred, alpha, b, w, scrie=print):
    """Afișarea cerută de temă, pentru mulțimea de antrenare."""
    scrie(f"{'Nr.':>5} | {'Real':>5} | {'Prezis':>6} | Corect")
    scrie("-" * 34)
    for i in range(len(y)):
        corect = "da" if y[i] == y_pred[i] else "NU"
        scrie(f"{i + 1:>5} | {y[i]:>+5.0f} | {y_pred[i]:>+6.0f} | {corect}")

    acuratete, matrice_confuzie = evalueaza(y, y_pred)
    nr_vectori_suport = int(np.sum(alpha > PRAG_VECTOR_SUPORT))

    scrie("")
    scrie(f"Acuratețe pe antrenare: {acuratete:.4f} "
          f"({int(round(acuratete * len(y)))} din {len(y)})")
    scrie("Matricea de confuzie (rânduri = real, coloane = prezis):")
    scrie(f"{'':<16}{'prezis -1':>10}{'prezis +1':>10}")
    scrie(f"{'real -1 (legit)':<16}{matrice_confuzie[0, 0]:>10}{matrice_confuzie[0, 1]:>10}")
    scrie(f"{'real +1 (phish)':<16}{matrice_confuzie[1, 0]:>10}{matrice_confuzie[1, 1]:>10}")
    scrie(f"Număr de vectori suport: {nr_vectori_suport} din {len(y)}")
    scrie(f"W(alpha) = {w:.4f}   b = {b:.4f}   "
          f"|suma alpha_i * y_i| = {abs(np.dot(alpha, y)):.2e}")
    return acuratete, matrice_confuzie, nr_vectori_suport


def citeste_argumente(argv=None):
    p = argparse.ArgumentParser(description="SVM antrenat cu algoritm evolutiv")
    p.add_argument("--demo", action="store_true",
                   help="rulează pe cele 6 puncte 2D în loc de phishing")
    p.add_argument("--n", type=int, default=400, help="mărimea eșantionului")
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--kernel", choices=["liniar", "rbf"], default="liniar")
    p.add_argument("--gamma", type=float, default=0.05, help="doar pentru rbf")
    p.add_argument("--b", dest="varianta_b", choices=["articol", "standard"],
                   default="articol")
    p.add_argument("--populatie", type=int, default=50)
    p.add_argument("--generatii", type=int, default=500)
    p.add_argument("--p-incrucisare", type=float, default=0.8)
    p.add_argument("--p-mutatie", type=float, default=None,
                   help="implicit 1/n (n = numărul de gene)")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None):
    arg = citeste_argumente(argv)

    if arg.demo:
        X, y = date_mici()
        sursa = "6 puncte 2D (testele lui A)"
    else:
        X, y = incarca_date(str(CALE_DATE))
        X, y = esantion(X, y, arg.n, arg.seed)
        sursa = f"Phishing Websites, eșantion stratificat de {len(y)} rânduri"

    p_mutatie = arg.p_mutatie if arg.p_mutatie is not None else 1.0 / len(y)
    parametri = Parametri(
        nr_cromozomi=arg.populatie,
        p_incrucisare=arg.p_incrucisare,
        p_mutatie=p_mutatie,
        nr_generatii=arg.generatii,
    )
    kernel = alege_kernel(arg.kernel, arg.gamma)

    print(f"Date: {sursa}")
    print(f"Kernel {arg.kernel}, C = {arg.C}, b varianta {arg.varianta_b}, "
          f"populație {arg.populatie}, {arg.generatii} generații, "
          f"p_mutatie = {p_mutatie:.4f}, seed {arg.seed}")
    print()

    alpha, b, _, w = antreneaza(X, y, arg.C, kernel, parametri, arg.seed,
                                arg.varianta_b)
    y_pred = prezice(alpha, b, X, y, X, kernel)
    afiseaza_rezultate(y, y_pred, alpha, b, w)


if __name__ == "__main__":
    main()
