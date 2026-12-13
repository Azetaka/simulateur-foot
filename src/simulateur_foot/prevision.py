"""Le modèle de l'application : Rue et Salvesen (rue_salvesen.py), retenu après comparaison (RAPPORT.md).

Ce module rassemble ce dont l'interface, le suivi des pronostics et les projections des
joueurs ont besoin : forces du jour, chances d'un match, grille des scores, simulation
de la fin de saison, et pronostics d'avant-match des matchs déjà joués.

La force d'un club est présentée en buts, plus parlante qu'une note : buts marqués et
encaissés par match contre un club moyen, sur terrain neutre, et leur différence (le
« niveau »). Un niveau de +0,8 : le club bat un adversaire moyen avec 0,8 but d'écart
en moyenne.
"""

import numpy as np
import pandas as pd

from . import dixon_coles, rue_salvesen
from .force_clubs import charger_matchs
from .modele import RESULTATS
from .prediction import SAISON_EN_COURS
from .simulation import calendrier, departager

NB_TIRAGES = 4000        # tirages des forces pour les chances d'un match
TAILLE_BLOC = 5000       # simulations traitées ensemble (mémoire)
JOURS_ENTRE_JOURNEES = 7  # pour dater les matchs restants que le calendrier ne donne pas


def charger(championnat):
    """Matchs du championnat avec les forces et les chances d'avant-match, et l'état des forces du jour.

    Colonnes ajoutées : niveau_dom, niveau_ext (niveau de chaque club avant le match), lam et
    mu (buts attendus), A, D, H (chances annoncées la veille, sans avoir vu le résultat).
    """
    matchs = charger_matchs(championnat)
    etat = rue_salvesen.ajuster(matchs)
    avant = etat.avant_match.loc[matchs.index]
    matchs = matchs.copy()
    matchs["niveau_dom"] = _niveau(etat, avant["att_dom"], avant["def_dom"])
    matchs["niveau_ext"] = _niveau(etat, avant["att_ext"], avant["def_ext"])
    matchs["lam"], matchs["mu"] = avant["lam"], avant["mu"]
    matchs[RESULTATS] = dixon_coles.probabilites_issues(avant["lam"].to_numpy(), avant["mu"].to_numpy(), etat.rho)
    return matchs, etat


def _buts_neutres(etat, attaque, defense):
    """Buts marqués et encaissés par match contre un club moyen, terrain neutre (demi-avantage)."""
    base = etat.constante + etat.avantage / 2
    return np.exp(base + np.asarray(attaque)), np.exp(base - np.asarray(defense))


def _niveau(etat, attaque, defense):
    pour, contre = _buts_neutres(etat, attaque, defense)
    return pour - contre


def forces(etat, clubs):
    """Force du jour de chaque club : buts marqués, encaissés, niveau et son incertitude (écart-type)."""
    position = {club: i for i, club in enumerate(etat.clubs)}
    i = np.array([position[club] for club in clubs])
    attaque, defense = etat.moyenne[i, 0], etat.moyenne[i, 1]
    pour, contre = _buts_neutres(etat, attaque, defense)
    # Incertitude du niveau par la méthode delta : d(niveau) = pour·d(att) + contre·d(déf)
    gradient = np.stack([pour, contre], axis=1)
    variance = np.einsum("ci,cij,cj->c", gradient, etat.covariance[i], gradient)
    return pd.DataFrame({"buts_pour": pour, "buts_contre": contre, "niveau": pour - contre,
                         "incertitude": np.sqrt(variance)}, index=list(clubs))


def avantage_terrain(etat):
    """Buts d'écart que vaut le fait de recevoir plutôt que de se déplacer, entre deux clubs moyens."""
    return float(np.exp(etat.constante + etat.avantage) - np.exp(etat.constante))


def _affiches(etat, dom, ext, dates):
    dates = pd.to_datetime(pd.Series(dates)) if dates is not None else None
    lendemain = etat.date(np.nanmax(etat.dernier_match) + 1)
    return pd.DataFrame({"HomeTeam": list(dom), "AwayTeam": list(ext),
                         "Date": dates.to_numpy() if dates is not None else lendemain})


def probabilites(etat, dom, ext, dates=None, nb=NB_TIRAGES, graine=0):
    """Chances A, D, H de chaque affiche, en tenant compte de l'incertitude sur les forces.

    dates : date de chaque match (par défaut, le lendemain du dernier match joué).
    """
    affiches = _affiches(etat, dom, ext, dates)
    if affiches.empty:
        return pd.DataFrame(columns=RESULTATS, dtype=float)
    tirees = rue_salvesen.probabilites_tirees(etat, affiches, nb, np.random.default_rng(graine))
    return pd.DataFrame(tirees.mean(axis=0), columns=RESULTATS)


def _buts_tires(etat, affiches, nb, generateur):
    """λ et μ de chaque affiche pour nb tirages des forces : tableaux (nb, matchs)."""
    position = {club: i for i, club in enumerate(etat.clubs)}
    jours = (affiches["Date"] - etat.origine).dt.days.to_numpy(dtype=float)
    lam = np.empty((nb, len(affiches)))
    mu = np.empty((nb, len(affiches)))
    for k, (dom, ext, jour) in enumerate(zip(affiches["HomeTeam"], affiches["AwayTeam"], jours)):
        forces_tirees = []
        for club in (dom, ext):
            i = position[club]
            ecart = max(jour - etat.dernier_match[i], 0)
            covariance = etat.covariance[i] + np.eye(2) * etat.tau2 * ecart
            forces_tirees.append(generateur.multivariate_normal(etat.moyenne[i], covariance, size=nb))
        (att_d, def_d), (att_e, def_e) = (f.T for f in forces_tirees)
        lam[:, k] = np.exp(etat.constante + etat.avantage + att_d - def_e)
        mu[:, k] = np.exp(etat.constante + att_e - def_d)
    return lam, mu


def grille_scores(etat, dom, ext, date=None, nb=NB_TIRAGES, graine=0):
    """Chance de chaque score (buts du club qui reçoit, buts de l'autre), incertitude comprise."""
    affiche = _affiches(etat, [dom], [ext], None if date is None else [date])
    lam, mu = _buts_tires(etat, affiche, nb, np.random.default_rng(graine))
    lam, mu = lam[:, 0], mu[:, 0]
    p_dom, p_ext = dixon_coles._poisson(lam), dixon_coles._poisson(mu)
    grille = p_dom[:, :, None] * p_ext[:, None, :]
    rho = etat.rho
    grille[:, 0, 0] *= 1 - lam * mu * rho
    grille[:, 0, 1] *= 1 + lam * rho
    grille[:, 1, 0] *= 1 + mu * rho
    grille[:, 1, 1] *= 1 - rho
    grille = grille.mean(axis=0)
    return grille / grille.sum()


def buts_attendus(etat, dom, ext):
    """Buts attendus de chaque club, avec les forces moyennes du jour."""
    position = {club: i for i, club in enumerate(etat.clubs)}
    d = np.array([position[c] for c in dom])
    e = np.array([position[c] for c in ext])
    lam = np.exp(etat.constante + etat.avantage + etat.moyenne[d, 0] - etat.moyenne[e, 1])
    mu = np.exp(etat.constante + etat.moyenne[e, 0] - etat.moyenne[d, 1])
    return lam, mu


def dater_restants(etat, restants, calendrier_connu=None, graine=0, premiers=None):
    """Date de chaque match restant : celle du calendrier si on la connaît, sinon une date estimée.

    Les matchs sans date sont répartis en journées (simulation.calendrier, la prochaine journée
    annoncée en premier), une journée par semaine après le dernier match joué.
    """
    restants = restants.reset_index(drop=True).copy()
    journee = calendrier(restants, graine, premiers)
    debut = etat.date(np.nanmax(etat.dernier_match))
    restants["Date"] = [debut + pd.Timedelta(days=JOURS_ENTRE_JOURNEES * (j + 1)) for j in journee]
    if calendrier_connu is not None and len(calendrier_connu):
        connues = calendrier_connu.drop_duplicates(["HomeTeam", "AwayTeam"]).set_index(["HomeTeam", "AwayTeam"])["Date"]
        cle = pd.MultiIndex.from_frame(restants[["HomeTeam", "AwayTeam"]])
        trouvees = connues.reindex(cle).to_numpy()
        restants["Date"] = np.where(pd.notna(trouvees), trouvees, restants["Date"].to_numpy())
        restants["Date"] = pd.to_datetime(restants["Date"])
    return restants.sort_values("Date", kind="stable").reset_index(drop=True)


def simuler(etat, table, restants, nb, graine=0, incertitude=True):
    """Points et rangs finaux simulés : tableaux (nb, clubs), clubs dans l'ordre de table.

    restants : HomeTeam, AwayTeam, Date (voir dater_restants). L'issue de chaque match est tirée
    selon les chances de Rue-Salvesen ; avec incertitude, les forces de chaque simulation sont
    tirées puis évoluent jusqu'à chaque match (rue_salvesen.probabilites_tirees) ; sans, ce
    sont les forces moyennes du jour, figées. L'écart de buts, qui départage les égalités, est
    tiré dans les lois de Poisson, en respectant l'issue.
    """
    generateur = np.random.default_rng(graine)
    clubs = list(table.index)
    position = {club: i for i, club in enumerate(clubs)}
    dom = restants["HomeTeam"].map(position).to_numpy()
    ext = restants["AwayTeam"].map(position).to_numpy()
    lam_moyen, mu_moyen = buts_attendus(etat, restants["HomeTeam"], restants["AwayTeam"])
    points = np.tile(table["points"].to_numpy(dtype=float), (nb, 1))
    diff = np.tile(table["diff_buts"].to_numpy(dtype=float), (nb, 1))
    for debut in range(0, nb, TAILLE_BLOC):
        taille = min(TAILLE_BLOC, nb - debut)
        if len(restants) == 0:
            break
        if incertitude:
            proba = rue_salvesen.probabilites_tirees(etat, restants, taille, generateur)
        else:
            proba = np.broadcast_to(dixon_coles.probabilites_issues(lam_moyen, mu_moyen, etat.rho),
                                    (taille, len(restants), 3))
        u = generateur.random((taille, len(restants), 1))
        issue = np.minimum((u > proba.cumsum(axis=-1)).sum(axis=-1), 2) - 1  # −1 A, 0 D, +1 H
        ecart = np.abs(generateur.poisson(lam_moyen, (taille, len(restants)))
                       - generateur.poisson(mu_moyen, (taille, len(restants))))
        ecart = issue * np.maximum(ecart, 1)
        bloc = slice(debut, debut + taille)
        for k in range(len(restants)):
            points[bloc, dom[k]] += np.where(issue[:, k] > 0, 3, np.where(issue[:, k] == 0, 1, 0))
            points[bloc, ext[k]] += np.where(issue[:, k] < 0, 3, np.where(issue[:, k] == 0, 1, 0))
            diff[bloc, dom[k]] += ecart[:, k]
            diff[bloc, ext[k]] -= ecart[:, k]
    return points, departager(table, points, generateur, diff)


def predictions_saison_test(championnat, saison):
    """Chances annoncées avant chaque match d'une saison passée, réglages choisis sans elle.

    Le filtre est réglé sur les saisons d'avant, puis parcourt la saison en mettant les forces
    à jour au fil des résultats, comme en conditions réelles : chaque match est prédit avant
    d'être vu. Renvoie les matchs de la saison et leurs chances A, D, H.
    """
    matchs = charger_matchs(championnat)
    jusqu_a = matchs[matchs["Saison"] <= saison]
    reglages, _ = rue_salvesen.regler(matchs[matchs["Saison"] < saison])
    statiques = dixon_coles.ajuster(matchs[matchs["Saison"] < saison])
    etat, lam, mu = rue_salvesen.filtrer(jusqu_a, reglages["tau2"], reglages["p0"], statiques, reglages["depart"])
    avant = etat.avant_match.loc[jusqu_a.index]
    test = jusqu_a[jusqu_a["Saison"] == saison]
    proba = dixon_coles.probabilites_issues(avant.loc[test.index, "lam"].to_numpy(),
                                            avant.loc[test.index, "mu"].to_numpy(), etat.rho)
    return test.reset_index(drop=True), pd.DataFrame(proba, columns=RESULTATS)


def saison_en_cours(matchs):
    return matchs[matchs["Saison"] == SAISON_EN_COURS]
