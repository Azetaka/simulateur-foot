"""Tests du modèle de Dixon-Coles, sur des données construites à la main ou simulées."""

from itertools import permutations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad
from scipy.stats import poisson

from simulateur_foot import dixon_coles as dc


def saisons_simulees(attaques, saisons=(2122, 2223, 2324), aller_retour=4, graine=0):
    """Saisons où chaque club marque selon sa force (λ = 1,3 × exp(attaque − attaque adverse))."""
    generateur = np.random.default_rng(graine)
    lignes = []
    for saison in saisons:
        date = pd.Timestamp(f"20{str(saison)[:2]}-08-01")
        for _ in range(aller_retour):
            for dom, ext in permutations(attaques, 2):
                x = generateur.poisson(1.3 * np.exp(attaques[dom] - attaques[ext] + 0.15))
                y = generateur.poisson(1.3 * np.exp(attaques[ext] - attaques[dom]))
                lignes.append((date, dom, ext, x, y, "H" if x > y else ("A" if x < y else "D"), saison))
                date += pd.Timedelta(days=1)
    return pd.DataFrame(lignes, columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "Saison"])


def grille_exacte(lam, mu, rho):
    """Grille des scores construite case par case, avec la correction τ de Dixon-Coles."""
    k = np.arange(dc.MAX_BUTS + 1)
    grille = poisson.pmf(k, lam)[:, None] * poisson.pmf(k, mu)[None, :]
    grille[0, 0] *= 1 - lam * mu * rho
    grille[0, 1] *= 1 + lam * rho
    grille[1, 0] *= 1 + mu * rho
    grille[1, 1] *= 1 - rho
    return grille


@pytest.mark.parametrize("rho", [0.0, -0.1, 0.08])
def test_probabilites_issues_egales_a_la_grille(rho):
    lam, mu = np.array([1.6, 0.7]), np.array([1.1, 2.0])
    proba = dc.probabilites_issues(lam, mu, rho)
    for i in range(2):
        grille = grille_exacte(lam[i], mu[i], rho)
        attendu = [np.triu(grille, 1).sum(), np.trace(grille), np.tril(grille, -1).sum()]  # A, D, H
        assert proba[i] == pytest.approx(np.array(attendu) / grille.sum(), abs=1e-5)  # coupure à MAX_BUTS


def test_nouveaux_venus():
    matchs = pd.DataFrame({"HomeTeam": ["A", "B", "A", "C"], "AwayTeam": ["B", "A", "C", "A"],
                           "Saison": [2122, 2122, 2223, 2223]})
    assert dc.nouveaux_venus(matchs) == {2122: set(), 2223: {"C"}}


def test_gradient_exact():
    matchs = saisons_simulees({"A": 0.4, "B": 0.0, "C": -0.4}, aller_retour=2)
    n = 3
    position = {c: i for i, c in enumerate("ABC")}
    arguments = (matchs["HomeTeam"].map(position).to_numpy(), matchs["AwayTeam"].map(position).to_numpy(),
                 np.zeros(len(matchs)), np.zeros(len(matchs)),
                 matchs["FTHG"].to_numpy(float), matchs["FTAG"].to_numpy(float),
                 np.linspace(0.5, 1, len(matchs)), n, 0.4)
    theta = np.random.default_rng(1).normal(0, 0.2, 2 * n + 5)
    theta[-1] = 0.05
    erreur = check_grad(lambda t: dc._objectif(t, *arguments)[0], lambda t: dc._objectif(t, *arguments)[1], theta)
    assert erreur < 1e-3


def test_ajuster_retrouve_l_ordre_des_forces():
    matchs = saisons_simulees({"A": 0.5, "B": 0.0, "C": -0.5})
    parametres = dc.ajuster(matchs)
    force = parametres.attaque() + parametres.defense()
    assert force["A"] > force["B"] > force["C"]
    assert parametres.theta[2 * 3 + 1] > 0  # avantage du terrain
    proba = dc.probabilites(parametres, ["A", "C"], ["C", "A"])
    assert proba[0, 2] > proba[1, 2]  # A gagne plus souvent chez lui contre C que C contre A
    assert proba.sum(axis=1) == pytest.approx([1, 1])


def test_effet_nouveau_venu_appris_sur_le_passe():
    """Des promus régulièrement faibles : l'effet nouveau venu appris est négatif."""
    generateur = np.random.default_rng(3)
    lignes, date = [], pd.Timestamp("2021-08-01")
    fixes = ["A", "B", "C"]
    for saison, promu in [(2122, "P0"), (2223, "P1"), (2324, "P2"), (2425, "P3")]:
        clubs = fixes + [promu]
        for _ in range(3):
            for dom, ext in permutations(clubs, 2):
                f_dom, f_ext = (-0.6 if dom == promu else 0), (-0.6 if ext == promu else 0)
                x, y = generateur.poisson(1.4 * np.exp(f_dom - f_ext)), generateur.poisson(1.2 * np.exp(f_ext - f_dom))
                lignes.append((date, dom, ext, x, y, "H" if x > y else ("A" if x < y else "D"), saison))
                date += pd.Timedelta(days=2)
    matchs = pd.DataFrame(lignes, columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "Saison"])
    # Saison 2425 coupée après 3 matchs, dont un seul de P3 : on ne sait presque rien de lui
    historique = pd.concat([matchs[matchs["Saison"] < 2425], matchs[matchs["Saison"] == 2425].head(3)])
    parametres = dc.ajuster(historique, xi=0.0005)
    n = len(parametres.clubs)
    assert parametres.nouveaux == {"P3"}
    assert parametres.theta[2 * n + 2] < -0.2  # effet nouveau venu en attaque
    proba = dc.probabilites(parametres, ["A"], ["P3"])
    assert proba[0, 2] > 0.55


def test_probabilites_tirees():
    matchs = saisons_simulees({"A": 0.5, "B": 0.0, "C": -0.5})
    parametres = dc.ajuster(matchs, incertitude=True)
    tirees = dc.probabilites_tirees(parametres, ["A", "B"], ["C", "A"], 500, np.random.default_rng(0))
    assert tirees.shape == (500, 2, 3)
    assert tirees.sum(axis=-1) == pytest.approx(np.ones((500, 2)))
    assert tirees.std(axis=0).min() > 0  # l'incertitude fait varier les chances
    assert tirees.mean(axis=0) == pytest.approx(dc.probabilites(parametres, ["A", "B"], ["C", "A"]), abs=0.03)


def test_regler_choisit_dans_la_grille():
    matchs = saisons_simulees({"A": 0.5, "B": 0.0, "C": -0.5, "D": 0.2})
    historique = pd.concat([matchs[matchs["Saison"] < 2324], matchs[matchs["Saison"] == 2324].head(12)])
    xi, sigma = dc.regler(historique, grille_xi=(0.001, 0.01), grille_sigma=(0.3,))
    assert xi in (0.001, 0.01) and sigma == 0.3
    # Pas assez de saisons pour régler : valeurs par défaut
    assert dc.regler(matchs[matchs["Saison"] < 2223]) == (dc.XI, dc.SIGMA)
