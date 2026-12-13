"""Évalue le simulateur complet sur les saisons passées.

Pour chaque championnat, chaque saison terminée et chaque point d'arrêt (5e, 11e et
20e journée), on ne garde que les matchs joués jusque-là, on simule la fin de saison
sur la vraie suite du calendrier, puis on compare aux points réellement pris :

- écart moyen : écart entre les points prévus (moyenne des simulations) et les points
  finaux, en moyenne sur les clubs ;
- écart annoncé : l'écart que le modèle s'attend lui-même à faire, d'après la
  dispersion de ses simulations. S'il est nettement plus petit que l'écart réel, le
  modèle est trop sûr de lui ;
- fourchette 80 % : part des clubs dont les points finaux tombent dans la fourchette
  « 8 fois sur 10 » (entre les quantiles 10 % et 90 % des simulations). Un modèle
  honnête y met 80 % des clubs ; fourchette 95 % : idem entre 2,5 % et 97,5 %.

Toutes les méthodes passent par la même interface (voir Methode) : on leur donne
l'historique des matchs jusqu'au point d'arrêt, elles rendent les chances A, D, H des
matchs suivants. La simulation (Monte-Carlo) et les mesures sont communes.

Les saisons évaluées sont celles qui ont au moins deux saisons complètes avant elles :
la première du fichier sert de rodage aux notes, la suivante d'apprentissage minimal.
"""

from typing import Protocol

import numpy as np
import pandas as pd

from . import dixon_coles, rue_salvesen
from .championnats import CHAMPIONNATS
from .force_clubs import K, POIDS_ECART, calculer_forces, charger_matchs, facteur_ecart, score_attendu
from .modele import RESULTATS
from .prediction import SAISON_EN_COURS, entrainer, probabilites_tableau
from .scores import entrainer_scores, tirer_ecarts
from .simulation import classement

JOURNEES = (5, 11, 20)
NB_SIMULATIONS = 2000
POINTS_DOM = np.array([0, 1, 3])  # issue 0 = A, 1 = D, 2 = H (ordre de RESULTATS)
POINTS_EXT = np.array([3, 1, 0])


class Methode(Protocol):
    """Ce qu'une méthode de prévision doit fournir pour être évaluée.

    ajuster(historique) : reçoit tous les matchs joués jusqu'au point d'arrêt (saisons
    précédentes comprises, colonnes de data/resultats.csv), triés par date.

    probabilites(a_jouer, nb, generateur) : chances A, D, H des matchs à venir
    (a_jouer : HomeTeam, AwayTeam, Date, dans l'ordre du calendrier). Tableau
    (matchs, 3) si les chances sont les mêmes dans toutes les simulations, ou
    (nb, matchs, 3) si la méthode tire une série de forces par simulation pour tenir
    compte de son incertitude.

    Une méthode dont les forces réagissent aux résultats tirés au sort (Elo évolutif)
    fournit à la place tirer_issues(a_jouer, nb, generateur) : issue de chaque match
    (0 = A, 1 = D, 2 = H), tableau (nb, matchs).
    """

    nom: str

    def ajuster(self, historique: pd.DataFrame) -> None: ...


def saisons_apprentissage(historique):
    """Saisons complètes de l'historique, sauf la première (rodage des notes)."""
    saisons = sorted(historique["Saison"].unique())
    return saisons[1:-1]


class Frequences:
    """Référence sans aucune information sur les clubs : les fréquences A, D, H passées."""

    nom = "Sans les clubs (fréquences)"

    def ajuster(self, historique):
        passe = historique[historique["Saison"].isin(saisons_apprentissage(historique))]
        self.proba = passe["FTR"].value_counts(normalize=True).reindex(RESULTATS).to_numpy()

    def probabilites(self, a_jouer, nb, generateur):
        return np.tile(self.proba, (len(a_jouer), 1))


class EloFige:
    """Elo et logistique de prediction.py, notes gelées au point d'arrêt."""

    nom = "Elo, notes figées"

    def ajuster(self, historique):
        self.matchs, self.notes = calculer_forces(historique)
        self.modele = entrainer(self.matchs, saisons_apprentissage(historique))

    def probabilites(self, a_jouer, nb, generateur):
        dom = a_jouer["HomeTeam"].map(self.notes).to_numpy(dtype=float)
        ext = a_jouer["AwayTeam"].map(self.notes).to_numpy(dtype=float)
        return probabilites_tableau(self.modele, dom, ext)


class EloEvolutif(EloFige):
    """Le simulateur actuel de l'application : les notes bougent après chaque match tiré.

    Même règle que simulation.simuler_notes_evolutives (écart de buts tiré par le
    modèle de score, mise à jour Elo pondérée par l'écart), mais sur le vrai calendrier.
    """

    nom = "Elo évolutif (actuel)"

    def ajuster(self, historique):
        super().ajuster(historique)
        self.modele_scores = entrainer_scores(self.matchs, saisons_apprentissage(historique))

    def tirer_issues(self, a_jouer, nb, generateur):
        clubs = sorted(self.notes)
        position = {club: i for i, club in enumerate(clubs)}
        dom = a_jouer["HomeTeam"].map(position).to_numpy()
        ext = a_jouer["AwayTeam"].map(position).to_numpy()
        elo = np.tile(np.array([self.notes[club] for club in clubs], dtype=float), (nb, 1))
        issues = np.empty((nb, len(a_jouer)), dtype=int)
        for i, (d, e) in enumerate(zip(dom, ext)):
            note_dom, note_ext = elo[:, d], elo[:, e]
            ecart = tirer_ecarts(self.modele_scores, self.modele, note_dom, note_ext, generateur)
            issues[:, i] = np.sign(ecart) + 1
            reel = issues[:, i] / 2
            correction = K * facteur_ecart(ecart, POIDS_ECART) * (reel - score_attendu(note_dom, note_ext))
            elo[:, d] += correction
            elo[:, e] -= correction
        return issues


class DixonColes:
    """Dixon-Coles (dixon_coles.py) : attaque et défense par club, paramètres estimés au point d'arrêt."""

    nom = "Dixon-Coles"
    incertitude = False

    def __init__(self, xi=None, sigma=None):
        """xi et sigma à None : réglés sur la saison précédente (dixon_coles.regler)."""
        self.xi, self.sigma = xi, sigma

    def ajuster(self, historique):
        xi, sigma = (self.xi, self.sigma) if self.xi is not None else dixon_coles.regler(historique)
        self.reglage = (xi, sigma)
        self.parametres = dixon_coles.ajuster(historique, xi, sigma, self.incertitude)

    def probabilites(self, a_jouer, nb, generateur):
        return dixon_coles.probabilites(self.parametres, a_jouer["HomeTeam"], a_jouer["AwayTeam"])


class DixonColesIncertain(DixonColes):
    """Dixon-Coles dont les paramètres sont tirés, à chaque simulation, dans leur loi d'incertitude."""

    nom = "Dixon-Coles + incertitude"
    incertitude = True

    def probabilites(self, a_jouer, nb, generateur):
        return dixon_coles.probabilites_tirees(self.parametres, a_jouer["HomeTeam"], a_jouer["AwayTeam"],
                                               nb, generateur)


class RueSalvesen:
    """Rue et Salvesen (rue_salvesen.py) : forces qui évoluent, tirées avec leur incertitude."""

    nom = "Rue-Salvesen"

    def ajuster(self, historique):
        self.etat = rue_salvesen.ajuster(historique)

    def probabilites(self, a_jouer, nb, generateur):
        return rue_salvesen.probabilites_tirees(self.etat, a_jouer, nb, generateur)


METHODES = [Frequences, EloFige, EloEvolutif, DixonColes, DixonColesIncertain, RueSalvesen]


def couper(matchs_saison, journee):
    """Sépare une saison en matchs joués jusqu'à la `journee`-ième journée et matchs à jouer.

    Une journée vaut (nombre de clubs / 2) matchs, pris dans l'ordre des dates : les
    matchs reportés sont donc comptés à la date où ils ont été joués.
    """
    nb_clubs = len(set(matchs_saison["HomeTeam"]) | set(matchs_saison["AwayTeam"]))
    saison = matchs_saison.sort_values("Date", kind="stable")
    n = journee * nb_clubs // 2
    return saison.iloc[:n], saison.iloc[n:]


def simuler_points(points_actuels, a_jouer, methode, nb, generateur):
    """Points finaux simulés : tableau (nb, clubs), clubs dans l'ordre de points_actuels."""
    clubs = list(points_actuels.index)
    if hasattr(methode, "tirer_issues"):
        issues = methode.tirer_issues(a_jouer, nb, generateur)
    else:
        proba = np.broadcast_to(methode.probabilites(a_jouer, nb, generateur), (nb, len(a_jouer), 3))
        u = generateur.random((nb, len(a_jouer), 1))
        issues = np.minimum((u > proba.cumsum(axis=-1)).sum(axis=-1), 2)
    # Matrices d'appartenance match → club, pour additionner les points de tous les matchs d'un coup
    place_dom = (a_jouer["HomeTeam"].to_numpy()[:, None] == np.array(clubs)[None, :]).astype(float)
    place_ext = (a_jouer["AwayTeam"].to_numpy()[:, None] == np.array(clubs)[None, :]).astype(float)
    return (points_actuels.to_numpy(dtype=float)[None, :]
            + POINTS_DOM[issues] @ place_dom + POINTS_EXT[issues] @ place_ext)


def mesurer(points_simules, finaux):
    """Une ligne par club : points prévus, fourchettes et points finaux réels."""
    prevus = points_simules.mean(axis=0)
    q = np.quantile(points_simules, [0.025, 0.10, 0.90, 0.975], axis=0)
    return pd.DataFrame({
        "prevus": prevus,
        "final": finaux,
        "ecart": np.abs(prevus - finaux),
        "ecart_annonce": np.abs(points_simules - prevus).mean(axis=0),
        "dans_80": (finaux >= q[1]) & (finaux <= q[2]),
        "dans_95": (finaux >= q[0]) & (finaux <= q[3]),
    })


def evaluer_saison(matchs, saison, journee, methode, nb=NB_SIMULATIONS, graine=0):
    """Mesures par club pour une saison, un point d'arrêt et une méthode déjà construite."""
    matchs_saison = matchs[matchs["Saison"] == saison]
    joues, a_jouer = couper(matchs_saison, journee)
    historique = pd.concat([matchs[matchs["Saison"] < saison], joues])
    methode.ajuster(historique)

    finaux = classement(matchs_saison)["points"].sort_index()
    points_actuels = classement(joues)["points"].reindex(finaux.index, fill_value=0)
    points_simules = simuler_points(points_actuels, a_jouer, methode, nb, np.random.default_rng(graine))
    mesures = mesurer(points_simules, finaux.to_numpy(dtype=float))
    mesures.insert(0, "club", finaux.index)
    return mesures


def saisons_evaluables(matchs):
    """Saisons terminées avec au moins deux saisons complètes avant elles."""
    saisons = sorted(s for s in matchs["Saison"].unique() if s != SAISON_EN_COURS)
    return saisons[2:]


def evaluer(methodes=METHODES, championnats=tuple(CHAMPIONNATS), journees=JOURNEES,
            nb=NB_SIMULATIONS, graine=0):
    """Mesures par club pour toutes les combinaisons méthode × championnat × saison × journée."""
    resultats = []
    for championnat in championnats:
        matchs = charger_matchs(championnat)
        for saison in saisons_evaluables(matchs):
            for journee in journees:
                for classe in methodes:
                    methode = classe()
                    mesures = evaluer_saison(matchs, saison, journee, methode, nb, graine)
                    mesures.insert(0, "journee", journee)
                    mesures.insert(0, "saison", saison)
                    mesures.insert(0, "championnat", championnat)
                    mesures.insert(0, "methode", methode.nom)
                    resultats.append(mesures)
    return pd.concat(resultats, ignore_index=True)


def synthese(detail, par=("methode", "journee")):
    """Moyennes des mesures, regroupées par méthode et par point d'arrêt."""
    return (detail.groupby(list(par), sort=False)
            .agg(ecart=("ecart", "mean"), ecart_annonce=("ecart_annonce", "mean"),
                 dans_80=("dans_80", "mean"), dans_95=("dans_95", "mean"), clubs=("club", "size")))


def main():
    detail = evaluer()
    saisons = sorted(detail["saison"].unique())
    print(f"Saisons évaluées : {', '.join(map(str, saisons))} · {len(CHAMPIONNATS)} championnats · "
          f"{NB_SIMULATIONS} simulations par fin de saison\n")
    print(f"{'méthode':<30}{'journée':>8}{'écart':>8}{'annoncé':>9}{'dans 80 %':>11}{'dans 95 %':>11}")
    for (nom, journee), ligne in synthese(detail).iterrows():
        print(f"{nom:<30}{journee:>8}{ligne.ecart:>8.2f}{ligne.ecart_annonce:>9.2f}"
              f"{ligne.dans_80:>11.0%}{ligne.dans_95:>11.0%}")
    print("\nÉcart : points prévus contre points finaux, en moyenne par club. Annoncé : l'écart que le "
          "modèle\ncroit faire. Un modèle honnête met 80 % et 95 % des clubs dans ses fourchettes.")
    return detail


if __name__ == "__main__":
    main()
