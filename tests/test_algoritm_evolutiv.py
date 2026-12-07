import numpy as np
import pytest

from src.algoritm_evolutiv import (
    Cromozom,
    Parametri,
    Problema,
    algoritm_evolutiv,
    calcul_adaptare,
    incrucisare,
    initializare,
    mutatie,
    selectie_competitie,
)


def sfera(x):
    return -np.sum(x ** 2)


def problema_sfera(numar_gene=5):
    return Problema(sfera, numar_gene, (-5.12, 5.12))


def test_algoritmul_ajunge_aproape_de_minimul_sferei():
    parametri = Parametri(50, 0.9, 0.1, 300)

    cel_mai_bun, _ = algoritm_evolutiv(problema_sfera(), parametri, seed=0)

    assert np.all(np.abs(cel_mai_bun.valori) < 0.1)
    assert cel_mai_bun.adaptare > -0.01


def test_elitismul_nu_pierde_cea_mai_buna_solutie():
    problema = problema_sfera()
    rezultate = [
        algoritm_evolutiv(problema, Parametri(30, 0.9, 0.1, g), seed=3)[0].adaptare
        for g in (5, 20, 80)
    ]

    assert rezultate[0] <= rezultate[1] <= rezultate[2]


def test_initializare_in_domeniu():
    rng = np.random.default_rng(0)
    populatie = initializare(problema_sfera(4), Parametri(20, 0.9, 0.1, 1), rng)

    assert len(populatie) == 20
    for cromozom in populatie:
        assert cromozom.valori.shape == (4,)
        assert np.all((cromozom.valori >= -5.12) & (cromozom.valori <= 5.12))


def test_selectia_nu_alege_niciodata_cel_mai_slab_cromozom():
    problema = problema_sfera(3)
    rng = np.random.default_rng(0)
    populatie = calcul_adaptare(
        initializare(problema, Parametri(5, 0.9, 0.1, 1), rng), problema)
    cel_mai_slab = min(populatie, key=lambda c: c.adaptare)

    parinti = selectie_competitie(populatie, 2, rng)

    assert len(parinti) == 2 * len(populatie)
    assert all(p is not cel_mai_slab for p in parinti)


def test_incrucisarea_da_copii_intre_parinti():
    p1 = Cromozom([0.0, 2.0, 4.0])
    p2 = Cromozom([1.0, 0.0, 4.0])

    c1, c2 = incrucisare(p1, p2, 1.0, np.random.default_rng(0))

    minim = np.minimum(p1.valori, p2.valori)
    maxim = np.maximum(p1.valori, p2.valori)
    for copil in (c1, c2):
        assert np.all((copil.valori >= minim) & (copil.valori <= maxim))
    assert np.allclose(c1.valori + c2.valori, p1.valori + p2.valori)


def test_fara_incrucisare_copiii_sunt_copii_ale_parintilor():
    p1 = Cromozom([1.0, 1.0])
    p2 = Cromozom([3.0, 3.0])

    c1, c2 = incrucisare(p1, p2, 0.0, np.random.default_rng(0))

    copii = sorted([c1.valori.tolist(), c2.valori.tolist()])
    assert copii == [[1.0, 1.0], [3.0, 3.0]]
    assert c1 is not p1 and c1 is not p2
    assert c1.valori is not p1.valori and c1.valori is not p2.valori


def test_mutatia_cu_probabilitate_0_nu_schimba_nimic():
    c = Cromozom([1.0, 2.0, 3.0])

    mutatie(c, 0.0, problema_sfera(3), np.random.default_rng(0))

    assert np.array_equal(c.valori, [1.0, 2.0, 3.0])


def test_mutatia_cu_probabilitate_1_reseteaza_in_domeniu():
    problema = Problema(sfera, 50, (10.0, 20.0))
    c = Cromozom(np.zeros(50))

    mutatie(c, 1.0, problema, np.random.default_rng(0))

    assert np.all((c.valori >= 10.0) & (c.valori <= 20.0))


def test_repararea_se_aplica_dupa_initializare_si_mutatie():
    apeluri = []

    def reparare(valori, rng):
        apeluri.append(len(valori))
        return np.abs(valori) 

    problema = Problema(sfera, 3, (-1.0, 1.0), reparare=reparare)
    rng = np.random.default_rng(0)

    populatie = initializare(problema, Parametri(4, 0.9, 0.1, 1), rng)
    assert len(apeluri) == 4
    assert all(np.all(c.valori >= 0) for c in populatie)

    copil = mutatie(Cromozom([-0.5, -0.5, -0.5]), 0.0, problema, rng)
    assert len(apeluri) == 5
    assert np.all(copil.valori >= 0)


@pytest.mark.parametrize("nr_cromozomi", [2, 3, 50, 51])
def test_populatia_ramane_exact_n(nr_cromozomi, monkeypatch):
    import src.algoritm_evolutiv as ae

    dimensiuni = []
    original = ae.calcul_adaptare

    def spion(populatie, problema):
        dimensiuni.append(len(populatie))
        return original(populatie, problema)

    monkeypatch.setattr(ae, "calcul_adaptare", spion)
    ae.algoritm_evolutiv(problema_sfera(3), Parametri(nr_cromozomi, 0.9, 0.1, 5), seed=0)

    assert dimensiuni[0] == nr_cromozomi
    assert all(d == nr_cromozomi - 1 for d in dimensiuni[1:])


def test_parametri_invalizi():
    with pytest.raises(ValueError):
        Parametri(1, 0.9, 0.1, 10)
    with pytest.raises(ValueError):
        Parametri(10, 1.5, 0.1, 10)
    with pytest.raises(ValueError):
        Parametri(10, 0.9, 0.1, 10, dim_competitie=11)
    with pytest.raises(ValueError):
        Problema(sfera, 3, (5.0, -5.0))

def test_istoricul_are_o_valoare_pe_generatie():
    _, istoric = algoritm_evolutiv(problema_sfera(), Parametri(20, 0.9, 0.1, 30), seed=0)

    assert len(istoric["maxim"]) == 31
    assert len(istoric["mediu"]) == 31


def test_istoricul_maxim_nu_scade_datorita_elitismului():
    _, istoric = algoritm_evolutiv(problema_sfera(), Parametri(20, 0.9, 0.1, 50), seed=1)

    maxim = np.array(istoric["maxim"])
    assert np.all(np.diff(maxim) >= 0)
    assert np.all(np.array(istoric["mediu"]) <= maxim + 1e-12)


def test_istoricul_se_termina_cu_cel_mai_bun():
    cel_mai_bun, istoric = algoritm_evolutiv(
        problema_sfera(), Parametri(20, 0.9, 0.1, 30), seed=2)

    assert istoric["maxim"][-1] == cel_mai_bun.adaptare


def test_graficul_se_salveaza(tmp_path):
    from src.algoritm_evolutiv import deseneaza_convergenta

    _, istoric = algoritm_evolutiv(problema_sfera(), Parametri(20, 0.9, 0.1, 10), seed=0)
    cale = deseneaza_convergenta(istoric, tmp_path / "B" / "convergenta.png")

    assert cale.exists()
    assert cale.stat().st_size > 0

def test_acelasi_seed_da_acelasi_rezultat():
    problema = problema_sfera()
    parametri = Parametri(30, 0.9, 0.1, 40)

    b1, istoric1 = algoritm_evolutiv(problema, parametri, seed=42)
    b2, istoric2 = algoritm_evolutiv(problema, parametri, seed=42)

    assert np.array_equal(b1.valori, b2.valori)
    assert b1.adaptare == b2.adaptare
    assert istoric1 == istoric2


def test_seed_diferit_da_rulare_diferita():
    problema = problema_sfera()
    parametri = Parametri(30, 0.9, 0.1, 40)

    b1, _ = algoritm_evolutiv(problema, parametri, seed=1)
    b2, _ = algoritm_evolutiv(problema, parametri, seed=2)

    assert not np.array_equal(b1.valori, b2.valori)


def test_reproductibil_si_cu_reparare_si_generator_global_modificat():
    def reparare(valori, rng):
        return np.abs(valori) * rng.uniform(0.9, 1.0)

    problema = Problema(sfera, 4, (-1.0, 1.0), reparare=reparare)
    parametri = Parametri(20, 0.9, 0.1, 20)

    np.random.seed(0)
    b1, _ = algoritm_evolutiv(problema, parametri, seed=7)
    np.random.seed(12345)
    np.random.uniform(size=100)
    b2, _ = algoritm_evolutiv(problema, parametri, seed=7)

    assert np.array_equal(b1.valori, b2.valori)