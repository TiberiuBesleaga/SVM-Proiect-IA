from pathlib import Path
import numpy as np
from sklearn.svm import SVC

from src.ajustare import ajustare
from src.algoritm_evolutiv import Parametri, Problema, algoritm_evolutiv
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


def compara_cu_sklearn(
    X: np.ndarray,
    y: np.ndarray,
    tip_kernel: str = "liniar",
    C: float = 1.0,
    gamma: float = 0.05,
    seed: int = 42,
) -> None:
    """
    Compară pe aceleași date (X, y), același kernel și același C:
      1. Referința sklearn.svm.SVC
      2. Funcțiile proprii SVM evaluate pe alpha din sklearn (verificare matematică)
      3. SVM antrenat cu algoritmul evolutiv (EA-SVM)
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

    # 1. Antrenare referință scikit-learn
    svc.fit(X, y)
    y_pred_sk = svc.predict(X)
    acc_sk, cm_sk = evalueaza(y, y_pred_sk)
    alpha_sk = extrage_alpha_sklearn(svc, n)
    b_sk = float(svc.intercept_[0])

    Q = matrice_Q(X, y, kernel_fn)
    w_sk = fitness_dual(alpha_sk, Q)
    nr_sv_sk = int(np.sum(alpha_sk > 1e-7))

    # 2. Verificare funcții proprii (b standard vs b articol) pe alpha optim
    b_nostru_std = calculeaza_b(alpha_sk, X, y, C, kernel_fn, varianta="standard")
    b_nostru_art = calculeaza_b(alpha_sk, X, y, C, kernel_fn, varianta="articol")
    y_pred_verif = prezice(alpha_sk, b_nostru_std, X, y, X, kernel_fn)
    acc_verif, _ = evalueaza(y, y_pred_verif)

    print(f"=== Comparație SVM | kernel={tip_kernel}, C={C} (n={n}) ===")
    print(f"[scikit-learn SVC]  W(alpha)={w_sk:.4f} | b={b_sk:.4f} | SV={nr_sv_sk} | Acuratețe={acc_sk:.4f}")
    print(f"[Verificare cod A]  W(alpha)={w_sk:.4f} | b_std={b_nostru_std:.4f} | b_art={b_nostru_art:.4f} | Acuratețe={acc_verif:.4f}")
    print(f"Matrice confuzie sklearn:\n{cm_sk}")

    # 3. Rulare SVM antrenat cu Algoritmul Evolutiv
    problema = Problema(
        functie_adaptare=lambda a: fitness_dual(a, Q),
        numar_gene=n,
        domeniu=(0.0, C),
        reparare=lambda a, rng: ajustare(a, y, C, rng),
    )
    parametri = Parametri(
        nr_cromozomi=50,
        p_incrucisare=0.8,
        p_mutatie=0.1,
        nr_generatii=200,
        dim_competitie=2,
    )

    cel_mai_bun, _ = algoritm_evolutiv(problema, parametri, seed=seed)
    alpha_ea = cel_mai_bun.valori

    w_ea = fitness_dual(alpha_ea, Q)
    nr_sv_ea = int(np.sum(alpha_ea > 1e-7))

    for var_b in ("standard", "articol"):
        b_ea = calculeaza_b(alpha_ea, X, y, C, kernel_fn, varianta=var_b)
        y_pred_ea = prezice(alpha_ea, b_ea, X, y, X, kernel_fn)
        acc_ea, cm_ea = evalueaza(y, y_pred_ea)
        print(f"[EA-SVM b={var_b:8s}] W(alpha)={w_ea:.4f} | b={b_ea:.4f} | SV={nr_sv_ea} | Acuratețe={acc_ea:.4f}")
        print(f"Matrice confuzie EA-SVM ({var_b}):\n{cm_ea}")


if __name__ == "__main__":
    radacina_proiect = Path(__file__).resolve().parent.parent
    cale_date = radacina_proiect / "data" / "Training Dataset.arff"

    X_complet, y_complet = incarca_date(str(cale_date))
    X_esantion, y_esantion = esantion(X_complet, y_complet, n=400, seed=42)

    compara_cu_sklearn(X_esantion, y_esantion, tip_kernel="liniar", C=1.0, seed=42)
    print()
    compara_cu_sklearn(X_esantion, y_esantion, tip_kernel="rbf", C=1.0, gamma=0.05, seed=42)