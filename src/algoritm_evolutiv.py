import numpy as np


class Problema:

    def __init__(self, functie_adaptare, numar_gene, domeniu, reparare=None):
        raise NotImplementedError


class Parametri:

    def __init__(self, nr_cromozomi, p_incrucisare, p_mutatie, nr_generatii,
                 dim_competitie=2):
        raise NotImplementedError


class Cromozom:

    def __init__(self, valori):
        raise NotImplementedError


def algoritm_evolutiv(problema, parametri, seed):

    raise NotImplementedError