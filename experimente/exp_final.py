"""Rularea finală pentru documentație (Persoana C).

Rulează configurația finală pe eșantionul de phishing cu mai multe seed-uri și
scrie în rezultate/C/:
  - rulare_finala.txt   afișarea completă pentru primul seed (rând cu rând)
  - convergenta.png     fitness-ul maxim și mediu pe generații, primul seed
  - seeduri.csv         acuratețe, vectori suport, W și b pentru fiecare seed
  - rezumat.txt         media și abaterea standard pe seed-uri

Rulare, din rădăcina proiectului:
    python -m experimente.exp_final
"""

import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.algoritm_evolutiv import Parametri
from src.date import esantion, incarca_date
from src.kernel import kernel_liniar
from src.main import CALE_DATE, PRAG_VECTOR_SUPORT, afiseaza_rezultate, antreneaza
from src.svm import calculeaza_b, evalueaza, prezice

DOSAR = Path(__file__).resolve().parent.parent / "rezultate" / "C"

N = 400
C = 1.0
SEED_DATE = 42
SEED_URI = [1, 2, 3, 4, 5]
POPULATIE = 50
GENERATII = 500
P_INCRUCISARE = 0.8


def deseneaza_convergenta(istoric, cale):
    generatii = range(len(istoric["maxim"]))
    plt.figure(figsize=(8, 5))
    plt.plot(generatii, istoric["maxim"], label="fitness maxim")
    plt.plot(generatii, istoric["mediu"], label="fitness mediu")
    plt.xlabel("Generația")
    plt.ylabel("W(alpha)")
    plt.title("Convergența EA-SVM pe phishing (kernel liniar, C = 1)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(cale, dpi=150)
    plt.close()


def main():
    DOSAR.mkdir(parents=True, exist_ok=True)

    X, y = incarca_date(str(CALE_DATE))
    X, y = esantion(X, y, N, SEED_DATE)
    parametri = Parametri(
        nr_cromozomi=POPULATIE,
        p_incrucisare=P_INCRUCISARE,
        p_mutatie=1.0 / N,
        nr_generatii=GENERATII,
    )

    randuri = []
    for indice, seed in enumerate(SEED_URI):
        start = time.time()
        alpha, b_articol, istoric, w = antreneaza(
            X, y, C, kernel_liniar, parametri, seed, "articol")
        durata = time.time() - start
        b_standard = calculeaza_b(alpha, X, y, C, kernel_liniar, "standard")

        y_pred_articol = prezice(alpha, b_articol, X, y, X, kernel_liniar)
        y_pred_standard = prezice(alpha, b_standard, X, y, X, kernel_liniar)
        acc_articol, _ = evalueaza(y, y_pred_articol)
        acc_standard, _ = evalueaza(y, y_pred_standard)

        randuri.append({
            "seed": seed,
            "acuratete_b_articol": acc_articol,
            "acuratete_b_standard": acc_standard,
            "vectori_suport": int(np.sum(alpha > PRAG_VECTOR_SUPORT)),
            "W": w,
            "b_articol": b_articol,
            "b_standard": b_standard,
            "secunde": durata,
        })
        print(f"seed {seed}: acuratețe {acc_articol:.4f} (b articol), "
              f"{acc_standard:.4f} (b standard), W = {w:.1f}, {durata:.0f} s")

        if indice == 0:
            linii = [
                f"Phishing Websites, {N} rânduri, kernel liniar, C = {C}, "
                f"b varianta articol, populație {POPULATIE}, {GENERATII} generații, "
                f"p_mutatie = 1/{N}, seed {seed}",
                "",
            ]
            afiseaza_rezultate(y, y_pred_articol, alpha, b_articol, w,
                               scrie=linii.append)
            (DOSAR / "rulare_finala.txt").write_text("\n".join(linii) + "\n",
                                                     encoding="utf-8")
            deseneaza_convergenta(istoric, DOSAR / "convergenta.png")

    with open(DOSAR / "seeduri.csv", "w", newline="", encoding="utf-8") as f:
        scriitor = csv.DictWriter(f, fieldnames=list(randuri[0]))
        scriitor.writeheader()
        scriitor.writerows(randuri)

    rezumat = [f"{len(SEED_URI)} seed-uri: {SEED_URI}"]
    for cheie in ("acuratete_b_articol", "acuratete_b_standard",
                  "vectori_suport", "W"):
        valori = np.array([r[cheie] for r in randuri], dtype=float)
        rezumat.append(f"{cheie}: medie {valori.mean():.4f}, "
                       f"abatere standard {valori.std(ddof=1):.4f}")
    (DOSAR / "rezumat.txt").write_text("\n".join(rezumat) + "\n", encoding="utf-8")
    print("\n".join(rezumat))
    print(f"Rezultatele sunt în {DOSAR}")


if __name__ == "__main__":
    main()
