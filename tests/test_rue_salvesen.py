"""Tests du modèle dynamique de Rue et Salvesen (filtre bayésien), sur des données simulées."""

from itertools import permutations

import numpy as np
import pandas as pd
import pytest

from simulateur_foot import dixon_coles as dc
from simulateur_foot import rue_salvesen as rs


def saisons_simulees(forces, saisons=(2122, 2223, 2324), aller_retour=3, graine=0, nouveaux=None):
    """Saisons où chaque club marque selon sa force ; `nouveaux` : {saison: (club, force)} ajoutés."""
    generateur = np.random.default_rng(graine)
    lignes, date = [], pd.Timestamp("2021-08-01")
    for saison in saisons:
        clubs = dict(forces)
        if nouveaux and saison in nouveaux:
            clubs[nouveaux[saison][0]] = nouveaux[saison][1]
        for _ in range(aller_retour):
            for dom, ext in permutations(clubs, 2):
                x = generateur.poisson(1.4 * np.exp(clubs[dom] - clubs[ext]))
                y = generateur.poisson(1.1 * np.exp(clubs[ext] - clubs[dom]))
                lignes.append((date, dom, ext, x, y, "H" if x > y else ("A" if x < y else "D"), saison))
                date += pd.Timedelta(days=3)
        date += pd.Timedelta(days=90)  # trêve d'été
    return pd.DataFrame(lignes, columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "Saison"])


def test_filtre_retrouve_l_ordre_des_forces():
    matchs = saisons_simulees({"A": 0.5, "B": 0.0, "C": -0.5})
    etat, lam, mu = rs.filtrer(matchs)
    force = dict(zip(etat.clubs, etat.moyenne.sum(axis=1)))
    assert force["A"] > force["B"] > force["C"]
    assert len(lam) == len(matchs) and (lam > 0).all() and (mu > 0).all()
    # Les forces sont mieux connues à la fin qu'au départ (P0)
    assert (etat.covariance[:, 0, 0] < rs.P0).all()


def test_pronostics_du_filtre_sans_regarder_le_resultat():
    """Changer le résultat d'un match ne change pas son propre pronostic, seulement les suivants."""
    matchs = saisons_simulees({"A": 0.3, "B": 0.0, "C": -0.3})
    modifie = matchs.copy()
    k = 40
    modifie.loc[k, ["FTHG", "FTAG", "FTR"]] = [6, 0, "H"]
    statiques = dc.ajuster(matchs)
    _, lam, _ = rs.filtrer(matchs, statiques=statiques)
    _, lam_modifie, _ = rs.filtrer(modifie, statiques=statiques)
    assert lam[:k + 1] == pytest.approx(lam_modifie[:k + 1])
    assert not np.allclose(lam[k + 1:], lam_modifie[k + 1:])


def test_nouveau_venu_repart_du_depart_choisi():
    matchs = saisons_simulees({"A": 0.3, "B": 0.0, "C": -0.3}, nouveaux={2324: ("N", -0.5)})
    historique = pd.concat([matchs[matchs["Saison"] < 2324], matchs[matchs["Saison"] == 2324].head(2)])
    assert "N" not in set(historique["HomeTeam"]) | set(historique["AwayTeam"])
    premier_n = matchs[(matchs["Saison"] == 2324) & ((matchs["HomeTeam"] == "N") | (matchs["AwayTeam"] == "N"))].index[0]
    jusqu_a_n = matchs.loc[:premier_n - 1]
    statiques = dc.ajuster(jusqu_a_n)
    _, lam_bas, _ = rs.filtrer(matchs.loc[:premier_n], statiques=statiques, depart=(-0.4, -0.4))
    _, lam_haut, _ = rs.filtrer(matchs.loc[:premier_n], statiques=statiques, depart=(0.4, 0.4))
    # Pronostic du premier match de N : ses buts (ou ceux encaissés) dépendent du départ choisi
    assert lam_bas[-1] != pytest.approx(lam_haut[-1])


def test_probabilites_tirees_coherentes():
    matchs = saisons_simulees({"A": 0.5, "B": 0.0, "C": -0.5})
    etat = rs.ajuster(matchs, {"tau2": rs.TAU2, "p0": rs.P0, "depart": None})
    debut = matchs["Date"].max() + pd.Timedelta(days=3)
    a_jouer = pd.DataFrame({"HomeTeam": ["A", "B", "A"], "AwayTeam": ["C", "A", "B"],
                            "Date": [debut, debut + pd.Timedelta(days=7), debut + pd.Timedelta(days=300)]})
    tirees = rs.probabilites_tirees(etat, a_jouer, 4000, np.random.default_rng(0))
    assert tirees.shape == (4000, 3, 3)
    assert tirees.sum(axis=-1) == pytest.approx(np.ones((4000, 3)))
    moyennes = rs.probabilites(etat, a_jouer["HomeTeam"], a_jouer["AwayTeam"])
    assert tirees[:, 0].mean(axis=0) == pytest.approx(moyennes[0], abs=0.03)
    # Plus le match est lointain, plus les forces ont pu bouger : chances plus dispersées
    assert tirees[:, 2, 2].std() > tirees[:, 0, 2].std()


def test_trajectoires_coherentes_au_sein_d_une_simulation():
    """Dans une simulation, deux matchs rapprochés des mêmes clubs partagent presque les mêmes forces.

    Si les forces étaient tirées indépendamment pour chaque match, la corrélation serait nulle.
    """
    matchs = saisons_simulees({"A": 0.2, "B": 0.0, "C": -0.2})
    etat = rs.ajuster(matchs, {"tau2": 1e-4, "p0": rs.P0, "depart": None})
    debut = matchs["Date"].max() + pd.Timedelta(days=3)
    a_jouer = pd.DataFrame({"HomeTeam": ["A", "A"], "AwayTeam": ["B", "B"],
                            "Date": [debut, debut + pd.Timedelta(days=1)]})
    tirees = rs.probabilites_tirees(etat, a_jouer, 3000, np.random.default_rng(1))
    assert np.corrcoef(tirees[:, 0, 2], tirees[:, 1, 2])[0, 1] > 0.9


def test_regler_choisit_dans_les_grilles():
    matchs = saisons_simulees({"A": 0.4, "B": 0.0, "C": -0.4}, nouveaux={2223: ("N", -0.6), 2324: ("M", -0.6)})
    reglages, _ = rs.regler(matchs, grille_tau2=(1e-5, 1e-3), grille_p0=(0.05,), grille_depart=(0.0, -0.5))
    assert reglages["tau2"] in (1e-5, 1e-3) and reglages["p0"] == 0.05
    assert reglages["depart"][0] in (0.0, -0.5) and reglages["depart"][1] in (0.0, -0.5)
