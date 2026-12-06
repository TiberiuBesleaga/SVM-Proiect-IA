from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import train_test_split


def incarca_date(cale: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Încarcă setul Phishing Websites (.arff sau .csv) și returnează (X, y),
    unde X are forma (n, d), iar y are forma (n,) cu valori în {-1.0, +1.0}
    (+1.0 = phishing, -1.0 = legitim).
    """
    extensie = Path(cale).suffix.lower()

    if extensie == ".arff":
        date_brute, _ = arff.loadarff(cale)
        df = pd.DataFrame(date_brute)
        # În .arff, valorile nominale sunt citite ca bytes (ex. b'-1', b'1')
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].str.decode("utf-8")
        matrice = df.astype(np.float64).to_numpy()
    elif extensie == ".csv":
        df = pd.read_csv(cale)
        matrice = df.astype(np.float64).to_numpy()
    else:
        raise ValueError(f"Format nesuportat: {extensie}. Folosește .arff sau .csv.")

    X = matrice[:, :-1].astype(np.float64)
    y_brut = matrice[:, -1].astype(np.float64)

    # În setul UCI Phishing Websites: -1 = phishing, 1 = legitim.
    # Convertim la convenția proiectului: +1.0 = phishing, -1.0 = legitim.
    y = -y_brut

    valori_unice = set(np.unique(y))
    if not valori_unice.issubset({-1.0, 1.0}):
        raise ValueError(f"Etichete neașteptate în y: {valori_unice}")

    return X, y


def esantion(X: np.ndarray, y: np.ndarray, n: int = 400, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """
    Extrage un eșantion stratificat de dimensiune n (recomandat 300-500),
    păstrând proporția claselor din (X, y).
    """
    if n <= 0 or n > len(y):
        raise ValueError(f"Dimensiunea eșantionului n={n} trebuie să fie între 1 și {len(y)}.")

    if n == len(y):
        return X.copy(), y.copy()

    X_sub, _, y_sub, _ = train_test_split(
        X,
        y,
        train_size=n,
        stratify=y,
        random_state=seed,
    )
    return X_sub, y_sub