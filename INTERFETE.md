# Contractul dintre module (INTERFETE.md)

Tipuri standard folosite în tot proiectul:
- `X`: `numpy.ndarray` de formă `(n, d)`
- `y`: `numpy.ndarray` de formă `(n,)` cu valori strict în `{-1.0, +1.0}`
- `alpha`: `numpy.ndarray` de formă `(n,)`

## Robert (`src/date.py`, `src/kernel.py`, `src/svm.py`)
- `incarca_date(cale) -> X, y`
- `esantion(X, y, n, seed) -> X, y`  # eșantionare stratificată
- `kernel_liniar(a, b) -> float`
- `kernel_rbf(a, b, gamma) -> float`
- `matrice_Q(X, y, kernel) -> Q`  # Q[i, j] = y_i * y_j * K(x_i, x_j)
- `fitness_dual(alpha, Q) -> float`  # W(alpha), de maximizat
- `calculeaza_b(alpha, X, y, C, kernel, varianta) -> b`  # varianta: "articol" sau "standard"
- `prezice(alpha, b, X_antr, y_antr, X_nou, kernel) -> y_pred`
- `evalueaza(y, y_pred) -> acuratete, matrice_confuzie`

## Cosmina (`src/algoritm_evolutiv.py`)
- `Problema(functie_adaptare, numar_gene, domeniu, reparare=None)`
- `Parametri(nr_cromozomi, p_incrucisare, p_mutatie, nr_generatii, dim_competitie=2)`
- `algoritm_evolutiv(problema, parametri, seed) -> cel_mai_bun, istoric`

## Tiberiu (`src/ajustare.py`, `src/main.py`)
- `ajustare(alpha, y, C, rng) -> alpha`  # procedura din secțiunea V.C