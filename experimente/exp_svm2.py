from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.svm import SVC

from src.ajustare import ajustare
from src.algoritm_evolutiv import (
    Parametri,
    Problema,
    algoritm_evolutiv,
    deseneaza_convergenta,
)
from src.date import esantion, incarca_date
from src.kernel import kernel_liniar, kernel_rbf, matrice_Q
from src.svm import calculeaza_b, evalueaza, fitness_dual, prezice


def extrage_alpha_sklearn(svc: SVC, n_exemple: int) -> np.ndarray:
    """
    Reconstruiește vectorul complet alpha de dimensiune (n_exemple,)
    din atributele interne ale unui model sklearn.svm.SVC antrenat.
    """
    alpha = np.zeros(n_exemple, dtype=np.float64)
    alpha[svc.support_] = np.abs(svc.dual_coef_[0])
    return alpha


def ruleaza_configuratie(
    X: np.ndarray,
    y: np.ndarray,
    tip_kernel: str,
    C: float,
    gamma: float,
    parametri_ea: Parametri,
    seed: int,
    dir_rezultate: Path,
) -> tuple[list[dict], str]:
    """
    Rulează o configurație (kernel, C) pentru:
      - referința sklearn.svm.SVC
      - SVM antrenat cu algoritmul evolutiv (EA-SVM), evaluat cu b 'standard' și 'articol'
    Salvează graficul de convergență în dir_rezultate și returnează rândurile de tabel + raportul text.
    """
    n = X.shape[0]

    if tip_kernel == "liniar":
        kernel_fn = kernel_liniar
        svc = SVC(C=C, kernel="linear")
    elif tip_kernel == "rbf":
        kernel_fn = lambda a, b: kernel_rbf(a, b, gamma=gamma)
        svc = SVC(C=C, kernel="rbf", gamma=gamma)
    else:
        raise ValueError(f"Kernel necunoscut: {tip_kernel}")

    # 1. Referința scikit-learn
    svc.fit(X, y)
    y_pred_sk = svc.predict(X)
    acc_sk, cm_sk = evalueaza(y, y_pred_sk)
    alpha_sk = extrage_alpha_sklearn(svc, n)
    b_sk = float(svc.intercept_[0])

    Q = matrice_Q(X, y, kernel_fn)
    w_sk = fitness_dual(alpha_sk, Q)
    nr_sv_sk = int(np.sum(alpha_sk > 1e-7))

    # 2. Antrenare EA-SVM
    problema = Problema(
        functie_adaptare=lambda a: fitness_dual(a, Q),
        numar_gene=n,
        domeniu=(0.0, C),
        reparare=lambda a, rng: ajustare(a, y, C, rng),
    )

    cel_mai_bun, istoric = algoritm_evolutiv(problema, parametri_ea, seed=seed)
    alpha_ea = cel_mai_bun.valori
    w_ea = fitness_dual(alpha_ea, Q)
    nr_sv_ea = int(np.sum(alpha_ea > 1e-7))

    # Salvăm graficul de convergență pentru această combinație (kernel, C)
    nume_grafic_conv = f"convergenta_{tip_kernel}_C{str(C).replace('.', '_')}.png"
    deseneaza_convergenta(
        istoric,
        dir_rezultate / nume_grafic_conv,
        titlu=f"Convergență EA-SVM | kernel={tip_kernel}, C={C}",
    )

    linii_raport = [
        f"======================================================================",
        f"Configurație: kernel={tip_kernel} | C={C} | n={n} | seed={seed}",
        f"----------------------------------------------------------------------",
        f"[scikit-learn SVC]  W(alpha)={w_sk:8.4f} | b={b_sk:8.4f} | SV={nr_sv_sk:3d} | Acuratețe={acc_sk:.4f}",
        f"Matrice confuzie sklearn:\n{cm_sk}",
    ]

    randuri_tabel = []
    for var_b in ("standard", "articol"):
        b_ea = calculeaza_b(alpha_ea, X, y, C, kernel_fn, varianta=var_b)
        y_pred_ea = prezice(alpha_ea, b_ea, X, y, X, kernel_fn)
        acc_ea, cm_ea = evalueaza(y, y_pred_ea)

        # Evaluăm și b pe soluția optimă sklearn pentru a izola efectul formulei lui b
        b_sk_var = calculeaza_b(alpha_sk, X, y, C, kernel_fn, varianta=var_b)
        acc_sk_var, _ = evalueaza(
            y, prezice(alpha_sk, b_sk_var, X, y, X, kernel_fn)
        )

        linii_raport.append(
            f"[EA-SVM b={var_b:8s}] W(alpha)={w_ea:8.4f} | b={b_ea:8.4f} | SV={nr_sv_ea:3d} | Acuratețe={acc_ea:.4f}"
        )
        linii_raport.append(f"Matrice confuzie EA-SVM ({var_b}):\n{cm_ea}")

        randuri_tabel.append(
            {
                "kernel": tip_kernel,
                "C": C,
                "varianta_b": var_b,
                "W_EA": round(w_ea, 4),
                "W_sklearn": round(w_sk, 4),
                "b_EA": round(b_ea, 4),
                "b_sklearn": round(b_sk, 4),
                "b_optim_cu_formula_var": round(b_sk_var, 4),
                "SV_EA": nr_sv_ea,
                "SV_sklearn": nr_sv_sk,
                "Acuratete_EA": round(acc_ea, 4),
                "Acuratete_optim_var_b": round(acc_sk_var, 4),
                "Acuratete_sklearn": round(acc_sk, 4),
            }
        )

    raport_text = "\n".join(linii_raport)
    print(raport_text + "\n")
    return randuri_tabel, raport_text


def genereaza_grafice_comparative(df: pd.DataFrame, dir_rezultate: Path) -> None:
    """
    Generează două grafice comparative în rezultate/A/:
      1. Comparația acurateței: EA-SVM (b standard vs b articol) vs scikit-learn SVC
      2. Comparația funcției duale W(alpha): EA-SVM vs scikit-learn SVC
    """
    kernels = ["liniar", "rbf"]
    valori_C = sorted(df["C"].unique())

    # --- Grafic 1: Acuratețe ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    latime = 0.25
    x_poz = np.arange(len(valori_C))

    for idx, k_nume in enumerate(kernels):
        ax = axes[idx]
        sub_std = df[(df["kernel"] == k_nume) & (df["varianta_b"] == "standard")].sort_values("C")
        sub_art = df[(df["kernel"] == k_nume) & (df["varianta_b"] == "articol")].sort_values("C")

        ax.bar(x_poz - latime, sub_std["Acuratete_EA"] * 100, width=latime, label="EA-SVM (b standard)")
        ax.bar(x_poz, sub_art["Acuratete_EA"] * 100, width=latime, label="EA-SVM (b articol)")
        ax.bar(x_poz + latime, sub_std["Acuratete_sklearn"] * 100, width=latime, label="scikit-learn SVC")

        ax.set_title(f"Kernel {k_nume.upper()}")
        ax.set_xlabel("Parametrul C")
        ax.set_xticks(x_poz)
        ax.set_xticklabels([str(c) for c in valori_C])
        ax.set_ylim(50, 102)
        ax.grid(axis="y", alpha=0.3)
        if idx == 0:
            ax.set_ylabel("Acuratețe pe antrenare (%)")
        ax.legend(loc="lower right")

    fig.suptitle("Comparație acuratețe: EA-SVM (variante b) vs. scikit-learn SVC", fontsize=13)
    fig.tight_layout()
    fig.savefig(dir_rezultate / "comparatie_acuratete_kernel_C.png", dpi=150)
    plt.close(fig)

    # --- Grafic 2: Funcția obiectiv duală W(alpha) ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    latime_w = 0.35

    for idx, k_nume in enumerate(kernels):
        ax = axes[idx]
        sub = df[(df["kernel"] == k_nume) & (df["varianta_b"] == "standard")].sort_values("C")

        ax.bar(x_poz - latime_w / 2, sub["W_EA"], width=latime_w, label="W(alpha) EA-SVM")
        ax.bar(x_poz + latime_w / 2, sub["W_sklearn"], width=latime_w, label="W(alpha) scikit-learn")

        ax.set_title(f"Kernel {k_nume.upper()} — Maximul dual W(alpha)")
        ax.set_xlabel("Parametrul C")
        ax.set_xticks(x_poz)
        ax.set_xticklabels([str(c) for c in valori_C])
        ax.set_ylabel("W(alpha)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()

    fig.suptitle("Comparație valoare funcție duală W(alpha): EA-SVM vs. optimul exact", fontsize=13)
    fig.tight_layout()
    fig.savefig(dir_rezultate / "comparatie_W_dual.png", dpi=150)
    plt.close(fig)


def ruleaza_toate_experimentele() -> None:
    radacina_proiect = Path(__file__).resolve().parent.parent
    cale_date = radacina_proiect / "data" / "Training Dataset.arff"
    dir_rezultate = radacina_proiect / "rezultate" / "A"
    dir_rezultate.mkdir(parents=True, exist_ok=True)

    X_complet, y_complet = incarca_date(str(cale_date))
    X_esantion, y_esantion = esantion(X_complet, y_complet, n=400, seed=42)

    parametri_ea = Parametri(
        nr_cromozomi=50,
        p_incrucisare=0.8,
        p_mutatie=0.1,
        nr_generatii=250,
        dim_competitie=2,
    )

    toate_randurile = []
    toate_rapoartele = []

    for tip_kernel in ("liniar", "rbf"):
        for C in (0.5, 1.0, 5.0):
            randuri, raport = ruleaza_configuratie(
                X=X_esantion,
                y=y_esantion,
                tip_kernel=tip_kernel,
                C=C,
                gamma=0.05,
                parametri_ea=parametri_ea,
                seed=42,
                dir_rezultate=dir_rezultate,
            )
            toate_randurile.extend(randuri)
            toate_rapoartele.append(raport)

    df_rezultate = pd.DataFrame(toate_randurile)
    cale_csv = dir_rezultate / "tabel_experimente_svm.csv"
    df_rezultate.to_csv(cale_csv, index=False)

    cale_txt = dir_rezultate / "rezumat_experimente_svm.txt"
    cale_txt.write_text("\n\n".join(toate_rapoartele), encoding="utf-8")

    genereaza_grafice_comparative(df_rezultate, dir_rezultate)

    print("=== TABEL REZUMAT FINAL (salvat în rezultate/A/tabel_experimente_svm.csv) ===")
    print(df_rezultate.to_string(index=False))


if __name__ == "__main__":
    ruleaza_toate_experimentele()