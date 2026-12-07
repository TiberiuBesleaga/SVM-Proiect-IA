import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.svm import SVC


RADACINA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RADACINA))

from src.ajustare import ajustare  
from src.algoritm_evolutiv import Parametri, Problema, algoritm_evolutiv 
from src.date import esantion, incarca_date  
from src.kernel import kernel_liniar, matrice_Q 
from src.svm import fitness_dual 


CALE_DATE = RADACINA / "data" / "Training Dataset.arff"
N_ESANTION = 300
SEED_ESANTION = 42
C = 1.0
P_INCRUCISARE = 0.9
POPULATII = [50, 100]
GENERATII_CITITE = [100, 500, 1500]
PRAG_ALFA = 1e-8 


def pregateste_problema():
    """Eșantionul de phishing, matricea Q și problema pentru algoritm."""
    X, y = incarca_date(CALE_DATE)
    X, y = esantion(X, y, N_ESANTION, SEED_ESANTION)
    Q = matrice_Q(X, y, kernel_liniar)

    problema = Problema(
        functie_adaptare=lambda alfa: fitness_dual(alfa, Q),
        numar_gene=len(y),
        domeniu=(0.0, C),
        reparare=lambda alfa, rng: ajustare(alfa, y, C, rng),
    )
    return X, y, Q, problema


def optim_referinta(X, y, Q):
    """W* calculat cu scikit-learn (SMO), folosit doar ca reper."""
    svc = SVC(kernel="linear", C=C).fit(X, y)
    alfa = np.zeros(len(y))
    alfa[svc.support_] = np.abs(svc.dual_coef_[0])
    return fitness_dual(alfa, Q), len(svc.support_)


def rulari_facute(cale_csv):
    """Combinațiile (rata, populatie, seed) deja salvate."""
    if not cale_csv.exists():
        return set()
    df = pd.read_csv(cale_csv, dtype={"rata": str})
    return set(zip(df["rata"], df["populatie"], df["seed"]))


def salveaza_rand(cale_csv, rand):
    """Adaugă un rând în CSV imediat după fiecare rulare."""
    exista = cale_csv.exists()
    with open(cale_csv, "a", newline="", encoding="utf-8") as f:
        scriitor = csv.DictWriter(f, fieldnames=list(rand.keys()))
        if not exista:
            scriitor.writeheader()
        scriitor.writerow(rand)


def ruleaza_experimentele(problema, n, seeds, nr_generatii, folder):
    rate = {"0.1": 0.1, "0.01": 0.01, "1/n": 1.0 / n}
    generatii = sorted({g for g in GENERATII_CITITE if g <= nr_generatii} | {nr_generatii})

    cale_csv = folder / "rulari.csv"
    folder_istorice = folder / "istorice"
    folder_istorice.mkdir(parents=True, exist_ok=True)
    facute = rulari_facute(cale_csv)

    total = len(rate) * len(POPULATII) * len(seeds)
    contor = 0
    for eticheta, p_mutatie in rate.items():
        for populatie in POPULATII:
            for seed in seeds:
                contor += 1
                if (eticheta, populatie, seed) in facute:
                    print(f"[{contor}/{total}] rata={eticheta} pop={populatie} "
                          f"seed={seed}: deja făcută, o sar")
                    continue

                parametri = Parametri(populatie, P_INCRUCISARE, p_mutatie, nr_generatii)
                start = time.perf_counter()
                cel_mai_bun, istoric = algoritm_evolutiv(problema, parametri, seed)
                durata = time.perf_counter() - start

                rand = {"rata": eticheta, "populatie": populatie, "seed": seed}
                for g in generatii:
                    rand[f"W_{g}"] = istoric["maxim"][g]
                rand["nr_alfa_pozitiv"] = int(np.sum(cel_mai_bun.valori > PRAG_ALFA))
                rand["timp_s"] = round(durata, 1)
                salveaza_rand(cale_csv, rand)

                nume = f"r{eticheta.replace('/', '_')}_p{populatie}_s{seed}.npz"
                np.savez(folder_istorice / nume,
                         maxim=istoric["maxim"], mediu=istoric["mediu"])

                print(f"[{contor}/{total}] rata={eticheta} pop={populatie} seed={seed}: "
                      f"W={istoric['maxim'][-1]:.2f}, α>0: {rand['nr_alfa_pozitiv']}, "
                      f"{durata:.0f} s")
    return cale_csv, generatii


def rezuma(cale_csv, generatii, w_optim, folder):
    """Media plus minus abaterea standard pe fiecare combinație (rata, populatie)."""
    df = pd.read_csv(cale_csv, dtype={"rata": str})
    coloane = [f"W_{g}" for g in generatii] + ["nr_alfa_pozitiv", "timp_s"]
    rezumat = df.groupby(["rata", "populatie"], sort=False)[coloane].agg(["mean", "std"])

    tabel = pd.DataFrame(index=rezumat.index)
    for col in coloane:
        tabel[col] = [f"{m:.2f} ± {s:.2f}" for m, s in
                      zip(rezumat[(col, "mean")], rezumat[(col, "std")].fillna(0))]
    g_final = generatii[-1]
    tabel[f"distanta_optim_{g_final}"] = [
        f"{w_optim - m:.2f}" for m in rezumat[(f"W_{g_final}", "mean")]]
    tabel["nr_seeduri"] = df.groupby(["rata", "populatie"], sort=False).size()

    tabel.to_csv(folder / "rezumat.csv", encoding="utf-8")
    return tabel


def deseneaza_comparatia(folder, generatii, w_optim):
    """Pentru fiecare populație: distanța medie până la optim, pe generații,
    câte o curbă pentru fiecare rată de mutație."""
    for populatie in POPULATII:
        fig = Figure(figsize=(8, 5))
        ax = fig.subplots()
        for eticheta in ["0.1", "0.01", "1/n"]:
            fisiere = sorted((folder / "istorice").glob(
                f"r{eticheta.replace('/', '_')}_p{populatie}_s*.npz"))
            if not fisiere:
                continue
            maxime = np.array([np.load(f)["maxim"] for f in fisiere])
            distanta = np.maximum(w_optim - maxime.mean(axis=0), 1e-6)
            ax.plot(range(len(distanta)), distanta,
                    label=f"rata {eticheta} ({len(fisiere)} seed-uri)")
        ax.set_yscale("log")
        ax.set_xlabel("Generația")
        ax.set_ylabel("W* − W(α) (scară logaritmică)")
        ax.set_title(f"Distanța medie față de optim, populație {populatie}")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.savefig(folder / f"comparatie_rate_pop{populatie}.png",
                    dpi=120, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=5, help="câte seed-uri (implicit 5)")
    parser.add_argument("--rapid", action="store_true",
                        help="probă rapidă: 2 seed-uri, 30 de generații")
    args = parser.parse_args()

    if args.rapid:
        seeds, nr_generatii = [0, 1], 30
        folder = RADACINA / "rezultate" / "B" / "rapid"
    else:
        seeds, nr_generatii = list(range(args.seeds)), max(GENERATII_CITITE)
        folder = RADACINA / "rezultate" / "B"
    folder.mkdir(parents=True, exist_ok=True)

    X, y, Q, problema = pregateste_problema()
    w_optim, nr_sv_optim = optim_referinta(X, y, Q)
    print(f"Eșantion: {len(y)} site-uri ({int(np.sum(y > 0))} phishing). "
          f"Optim scikit-learn: W* = {w_optim:.2f}, {nr_sv_optim} vectori suport.\n")
    (folder / "referinta.txt").write_text(
        f"W* (scikit-learn, kernel liniar, C={C}) = {w_optim:.4f}\n"
        f"vectori suport = {nr_sv_optim}\n", encoding="utf-8")

    cale_csv, generatii = ruleaza_experimentele(problema, len(y), seeds, nr_generatii, folder)

    tabel = rezuma(cale_csv, generatii, w_optim, folder)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("\nRezumat (media ± abaterea standard):")
        print(tabel)
    deseneaza_comparatia(folder, generatii, w_optim)
    print(f"\nRezultatele sunt în {folder}")


if __name__ == "__main__":
    main()
