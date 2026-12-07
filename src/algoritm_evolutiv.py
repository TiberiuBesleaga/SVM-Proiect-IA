import numpy as np


class Problema:
    """Problema de optimizare.

    functie_adaptare(valori) -> de maximizat
    numar_gene: dimensiunea problemei (cate gene are un cromozom)
    domeniu: (minim, maxim), acelasi pentru toate genele
    reparare(valori, rng) -> se apeleaza dupa initializare si dupa mutatie

    """

    def __init__(self, functie_adaptare, numar_gene, domeniu, reparare=None):
        minim, maxim = domeniu
        if numar_gene < 1:
            raise ValueError("numar_gene trebuie sa fie cel putin 1")
        if minim >= maxim:
            raise ValueError("domeniul trebuie sa aiba minim < maxim")

        self.functie_adaptare = functie_adaptare
        self.numar_gene = numar_gene
        self.domeniu = (float(minim), float(maxim))
        self.reparare = reparare


class Parametri:
    """Parametrii algoritmului.

    dim_competitie: cati cromozomi diferiti participa la o competitie in selectie

    """

    def __init__(self, nr_cromozomi, p_incrucisare, p_mutatie, nr_generatii,
                 dim_competitie=2):
        if nr_cromozomi < 2:
            raise ValueError("populatia trebuie sa aiba cel putin 2 cromozomi")
        if not 0.0 <= p_incrucisare <= 1.0:
            raise ValueError("p_incrucisare trebuie sa fie in [0, 1]")
        if not 0.0 <= p_mutatie <= 1.0:
            raise ValueError("p_mutatie trebuie sa fie in [0, 1]")
        if nr_generatii < 1:
            raise ValueError("nr_generatii trebuie sa fie cel putin 1")
        if not 2 <= dim_competitie <= nr_cromozomi:
            raise ValueError("dim_competitie trebuie sa fie intre 2 si nr_cromozomi")

        self.nr_cromozomi = nr_cromozomi
        self.p_incrucisare = p_incrucisare
        self.p_mutatie = p_mutatie
        self.nr_generatii = nr_generatii
        self.dim_competitie = dim_competitie


class Cromozom:
    """Valorile genelor si adaptarea lor."""

    def __init__(self, valori):
        # np.array face o copie: doi cromozomi nu impart niciodata acelasi vector, 
        # deci mutatia unuia nu-l strica pe altul.
        self.valori = np.array(valori, dtype=np.float64)
        self.adaptare = None  # ptr mai tarziu

    def __repr__(self):
        return f"Cromozom(adaptare={self.adaptare}, valori={self.valori})"

def initializare(problema, parametri, rng):
    """Populatia initiala, cu valori uniforme în domeniul genelor."""

    minim, maxim = problema.domeniu
    populatie = []
    for _ in range(parametri.nr_cromozomi):
        valori = rng.uniform(minim, maxim, size=problema.numar_gene)
        if problema.reparare is not None:
            valori = problema.reparare(valori, rng)
        populatie.append(Cromozom(valori))
    return populatie

def calcul_adaptare(populatie, problema):
    """Calculează adaptarea fiecărui cromozom din populație."""
    for cromozom in populatie:
        cromozom.adaptare = float(problema.functie_adaptare(cromozom.valori))
    return populatie


def cel_mai_adaptat(populatie):
    """Cromozomul cu adaptarea cea mai mare"""
    return max(populatie, key=lambda cr: cr.adaptare)

def selectie_competitie(populatie, dim_competitie, rng):
    """ 2 * N parinti, castigatori """
    parinti = []
    for _ in range(2 * len(populatie)):
        indici = rng.choice(len(populatie), size=dim_competitie, replace=False)
        competitie = [populatie[i] for i in indici]
        parinti.append(cel_mai_adaptat(competitie))
    return parinti

def incrucisare(p1, p2, probabilitate, rng):
    """ Incrucisare aritmetica reala cu doi copii """

    if probabilitate < rng.uniform(0, 1):
        # nu se face incrucisarea, se copiaza parintii in ordine aleatorie
        if rng.uniform(0, 1) < 0.5:
            return Cromozom(p1.valori), Cromozom(p2.valori)
        else:
            return Cromozom(p2.valori), Cromozom(p1.valori)

    a = rng.uniform(0, 1)
    c1 = Cromozom(a * p1.valori + (1 - a) * p2.valori)
    c2 = Cromozom((1 - a) * p1.valori + a * p2.valori)
    return c1, c2

def mutatie(c, probabilitate, problema, rng):
    minim, maxim = problema.domeniu
    se_reseteaza = rng.uniform(0, 1, size=len(c.valori)) <= probabilitate
    c.valori[se_reseteaza] = rng.uniform(minim, maxim, size=int(se_reseteaza.sum()))
    if problema.reparare is not None:
        c.valori = np.array(problema.reparare(c.valori, rng), dtype=np.float64)
    return c

def inregistreaza(istoric, populatie):
    """Adaugă în istoric adaptarea maximă și medie a populației curente."""
    adaptari = [c.adaptare for c in populatie]
    istoric["maxim"].append(max(adaptari))
    istoric["mediu"].append(float(np.mean(adaptari)))


def deseneaza_convergenta(istoric, cale, titlu="Convergența algoritmului evolutiv"):
    """Desenează adaptarea maximă și medie pe generații și salvează
    graficul într-un fisier.
    """
    from pathlib import Path
    from matplotlib.figure import Figure

    generatii = range(len(istoric["maxim"]))
    fig = Figure(figsize=(8, 5))
    ax = fig.subplots()
    ax.plot(generatii, istoric["maxim"], label="adaptarea maximă")
    ax.plot(generatii, istoric["mediu"], label="adaptarea medie")
    ax.set_xlabel("Generația")
    ax.set_ylabel("Adaptarea")
    ax.set_title(titlu)
    ax.grid(True, alpha=0.3)
    ax.legend()

    cale = Path(cale)
    cale.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(cale, dpi=120, bbox_inches="tight")
    return cale

def algoritm_evolutiv(problema, parametri, seed):
    """ Algoritmul evolutiv cu elitism """
    rng = np.random.default_rng(seed)

    populatie = initializare(problema, parametri, rng)
    calcul_adaptare(populatie, problema)
    istoric = {"maxim": [], "mediu": []}
    inregistreaza(istoric, populatie)  # generatia 0, populatia initala

    for _ in range(parametri.nr_generatii):
        # elitism 
        populatie_noua = [cel_mai_adaptat(populatie)]

        parinti = selectie_competitie(populatie, parametri.dim_competitie, rng)

        copii = []
        for i in range(0, len(parinti), 2):
            if len(populatie_noua) + len(copii) >= parametri.nr_cromozomi:
                break
            c1, c2 = incrucisare(parinti[i], parinti[i + 1],
                                 parametri.p_incrucisare, rng)
            copii.append(mutatie(c1, parametri.p_mutatie, problema, rng))
            copii.append(mutatie(c2, parametri.p_mutatie, problema, rng))

        copii = copii[:parametri.nr_cromozomi - 1]

        calcul_adaptare(copii, problema)
        populatie = populatie_noua + copii
        inregistreaza(istoric, populatie)

    return cel_mai_adaptat(populatie), istoric