"""Tests de l'évaluation du simulateur sur les saisons passées, sur des données construites à la main."""

from itertools import permutations

import numpy as np
import pandas as pd
import pytest

from simulateur_foot.evaluation_saisons import (DixonColes, DixonColesIncertain, EloEvolutif, EloFige, Frequences,
                                                RueSalvesen,
                                                couper, evaluer_saison,
                                                mesurer, saisons_apprentissage, saisons_evaluables,
                                                simuler_points, synthese)

CLUBS = ["A", "B", "C", "D"]


def saisons_exemple(saisons=(2122, 2223, 2324, 2425), graine=0):
    """Saisons aller-retour de quatre clubs (12 matchs, 6 journées), résultats tirés au sort."""
    generateur = np.random.default_rng(graine)
    lignes = []
    for saison in saisons:
        debut = pd.Timestamp(f"20{str(saison)[:2]}-08-01")
        for i, (dom, ext) in enumerate(permutations(CLUBS, 2)):
            buts_dom, buts_ext = generateur.poisson(1.5), generateur.poisson(1.1)
            resultat = "H" if buts_dom > buts_ext else ("A" if buts_dom < buts_ext else "D")
            lignes.append((debut + pd.Timedelta(days=i), dom, ext, buts_dom, buts_ext, resultat, saison))
    return pd.DataFrame(lignes, columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "Saison"])


class Certaine:
    """Méthode factice : le club qui reçoit gagne toujours."""

    nom = "certaine"

    def ajuster(self, historique):
        pass

    def probabilites(self, a_jouer, nb, generateur):
        return np.tile([0.0, 0.0, 1.0], (len(a_jouer), 1))


def test_couper_garde_les_premieres_journees():
    saison = saisons_exemple()
    saison = saison[saison["Saison"] == 2324]
    joues, a_jouer = couper(saison, 2)
    assert len(joues) == 4 and len(a_jouer) == 8  # 2 matchs par journée avec 4 clubs
    assert joues["Date"].max() < a_jouer["Date"].min()


def test_saisons_apprentissage_et_evaluables():
    matchs = saisons_exemple()
    historique = pd.concat([matchs[matchs["Saison"] < 2425], matchs[matchs["Saison"] == 2425].head(3)])
    assert saisons_apprentissage(historique) == [2223, 2324]  # ni le rodage, ni la saison coupée
    assert saisons_evaluables(matchs) == [2324, 2425]


def test_simuler_points_issue_certaine():
    a_jouer = pd.DataFrame({"HomeTeam": ["A", "B", "A"], "AwayTeam": ["B", "C", "C"]})
    actuels = pd.Series([1, 2, 0], index=["A", "B", "C"])
    points = simuler_points(actuels, a_jouer, Certaine(), nb=5, generateur=np.random.default_rng(0))
    assert points.shape == (5, 3)
    assert (points == [[7, 5, 0]] * 5).all()


def test_simuler_points_accepte_des_chances_par_simulation():
    """Une méthode peut rendre (nb, matchs, 3) : une série de chances par simulation."""

    class ParSimulation(Certaine):
        def probabilites(self, a_jouer, nb, generateur):
            proba = np.zeros((nb, len(a_jouer), 3))
            proba[: nb // 2, :, 0] = 1  # première moitié : le club qui se déplace gagne
            proba[nb // 2:, :, 2] = 1   # seconde moitié : le club qui reçoit gagne
            return proba

    a_jouer = pd.DataFrame({"HomeTeam": ["A"], "AwayTeam": ["B"]})
    points = simuler_points(pd.Series([0, 0], index=["A", "B"]), a_jouer, ParSimulation(), 4,
                            np.random.default_rng(0))
    assert points.tolist() == [[0, 3], [0, 3], [3, 0], [3, 0]]


def test_simuler_points_frequences_proches_des_chances():
    a_jouer = pd.DataFrame({"HomeTeam": ["A"], "AwayTeam": ["B"]})
    methode = Frequences()
    methode.proba = np.array([0.2, 0.3, 0.5])
    points = simuler_points(pd.Series([0, 0], index=["A", "B"]), a_jouer, methode, 20_000,
                            np.random.default_rng(1))
    assert (points[:, 0] == 3).mean() == pytest.approx(0.5, abs=0.02)
    assert (points[:, 0] == 1).mean() == pytest.approx(0.3, abs=0.02)


def test_mesurer_fourchettes():
    simules = np.tile(np.arange(100, dtype=float)[:, None], (1, 3))  # de 0 à 99 points, pour 3 clubs
    mesures = mesurer(simules, np.array([50.0, 95.0, 99.5]))
    assert mesures["prevus"].tolist() == pytest.approx([49.5] * 3)
    assert mesures["dans_80"].tolist() == [True, False, False]
    assert mesures["dans_95"].tolist() == [True, True, False]
    assert mesures["ecart_annonce"].iloc[0] == pytest.approx(25)


@pytest.mark.parametrize("classe", [Frequences, EloFige, EloEvolutif, DixonColes, DixonColesIncertain,
                                    RueSalvesen])
def test_evaluer_saison_toutes_methodes(classe):
    matchs = saisons_exemple()
    mesures = evaluer_saison(matchs, 2425, 3, classe(), nb=200)
    assert sorted(mesures["club"]) == CLUBS
    finale = matchs[matchs["Saison"] == 2425]
    assert mesures["final"].sum() == pytest.approx(sum(3 if r != "D" else 2 for r in finale["FTR"]))
    # Points prévus : ceux déjà pris plus ceux des 6 matchs restants (2 ou 3 par match)
    assert 12 <= mesures["prevus"].sum() - (mesures["final"].sum() - sum(
        3 if r != "D" else 2 for r in finale.sort_values("Date").iloc[6:]["FTR"])) <= 18


def test_evaluer_saison_sans_fuite_du_futur():
    """Changer les résultats après le point d'arrêt ne change pas les points prévus."""
    matchs = saisons_exemple()
    modifie = matchs.copy()
    fin = (modifie["Saison"] == 2425) & (modifie["Date"] >= modifie[modifie["Saison"] == 2425]["Date"].nlargest(6).min())
    modifie.loc[fin, ["FTHG", "FTAG", "FTR"]] = [5, 0, "H"]
    avant = evaluer_saison(matchs, 2425, 3, EloFige(), nb=300)
    apres = evaluer_saison(modifie, 2425, 3, EloFige(), nb=300)
    assert avant["prevus"].tolist() == pytest.approx(apres["prevus"].tolist())
    assert avant["final"].tolist() != apres["final"].tolist()


def test_synthese():
    detail = pd.DataFrame({"methode": ["m"] * 4, "journee": [5, 5, 11, 11], "club": list("abcd"),
                           "ecart": [1, 3, 2, 2], "ecart_annonce": [1, 1, 1, 1],
                           "dans_80": [True, False, True, True], "dans_95": [True] * 4})
    resultat = synthese(detail)
    assert resultat.loc[("m", 5), "ecart"] == 2
    assert resultat.loc[("m", 5), "dans_80"] == 0.5
    assert resultat.loc[("m", 11), "clubs"] == 2
