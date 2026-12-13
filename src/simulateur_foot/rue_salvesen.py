"""Modèle dynamique de Rue et Salvesen (2000) : des forces qui évoluent dans le temps.

Même structure que Dixon-Coles (dixon_coles.py) : une attaque et une défense par club,
des buts selon une loi de Poisson,

    log λ = c + avantage + attaque[dom] − défense[ext]     (club qui reçoit)
    log μ = c + attaque[ext] − défense[dom]                (club qui se déplace)

mais l'attaque et la défense de chaque club suivent un mouvement brownien : entre deux
matchs espacés de Δt jours, elles bougent au hasard, avec une variance TAU2 × Δt. Le
modèle connaît donc l'incertitude sur la force de chaque club, et sait qu'elle grandit
avec le temps : un club qui n'a pas joué depuis l'été est moins bien connu.

Estimation : Rue et Salvesen utilisent un échantillonneur MCMC. On utilise ici un filtre
bayésien approché, bien plus rapide : on parcourt les matchs dans l'ordre ; chaque club
a une loi normale sur (attaque, défense) ; entre deux matchs sa variance grandit ;
après un match, la loi est mise à jour par approximation de Laplace (quelques pas de
Newton sur la vraisemblance de Poisson). Les liens entre clubs créés par chaque match
sont oubliés, ce qui est l'approximation habituelle de ce type de filtre (Glicko).

c, l'avantage du terrain et ρ (petits scores) sont repris de Dixon-Coles, estimé sur le
même historique. Un club absent la saison précédente (promu, ou relégué de la division
supérieure en Ligue 2) repart d'un niveau de départ propre au championnat, avec la
variance initiale P0.

TAU2, P0 et le niveau de départ des nouveaux venus sont choisis automatiquement (regler) :
ceux qui maximisent la qualité des pronostics faits par le filtre sur l'historique,
chaque match étant prédit avant d'être vu. L'effet « nouveau venu » de Dixon-Coles ne
convient pas : il se confond avec la force propre des clubs qui ne restent qu'une saison,
et il en sort trop proche de 0 (promus surestimés de 3 points à la 5e journée).

Prévision : pour chaque simulation, on tire la force de chaque club au point d'arrêt,
puis sa trajectoire brownienne jusqu'à chacun de ses matchs restants. Les forces d'un
même club sont donc cohérentes d'un match à l'autre au sein d'une simulation.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import dixon_coles

TAU2 = 1e-4      # variance par jour de l'attaque et de la défense (écart-type ≈ 0,17 sur 300 jours)
P0 = 0.05        # variance initiale d'un club inconnu (écart-type ≈ 0,22)
GRILLE_TAU2 = (3e-5, 1e-4, 2e-4, 4e-4)
GRILLE_P0 = (0.02, 0.05)
GRILLE_DEPART = (0.1, 0.0, -0.1, -0.2, -0.3, -0.4)  # niveau de départ des nouveaux venus, essayé
                                                    # pour l'attaque puis pour la défense
PAS_NEWTON = 3
# Passage des forces (attaque et défense des deux clubs) aux log des buts (log λ, log μ)
_A = np.array([[1.0, 0.0, 0.0, -1.0],
               [0.0, -1.0, 1.0, 0.0]])


@dataclass
class Etat:
    """Loi de la force de chaque club au dernier match vu."""

    clubs: list
    moyenne: np.ndarray       # (clubs, 2) : attaque, défense
    covariance: np.ndarray    # (clubs, 2, 2)
    origine: pd.Timestamp      # date du premier match de l'historique (jour 0)
    dernier_match: np.ndarray  # (clubs,) jour du dernier match de chaque club, compté depuis l'origine
    constante: float
    avantage: float
    rho: float
    tau2: float
    avant_match: pd.DataFrame | None = None  # forces moyennes de chaque club avant chaque match vu
    reglages: dict | None = None

    def date(self, jour):
        return self.origine + pd.Timedelta(days=float(jour))


def filtrer(matchs, tau2=TAU2, p0=P0, statiques=None, depart=None):
    """Parcourt les matchs dans l'ordre et renvoie (état final, λ et μ prédits avant chaque match).

    statiques : paramètres Dixon-Coles dont on reprend c, avantage et ρ ; estimés sur
    `matchs` s'il n'est pas fourni. depart : (attaque, défense) de départ des nouveaux
    venus ; par défaut, l'effet nouveau venu de Dixon-Coles.
    """
    matchs = matchs.sort_values("Date", kind="stable")
    if statiques is None:
        statiques = dixon_coles.ajuster(matchs)
    n_dc = len(statiques.clubs)
    c, h, nv_att, nv_def, rho = statiques.theta[2 * n_dc:]
    if depart is not None:
        nv_att, nv_def = depart

    clubs = sorted(set(matchs["HomeTeam"]) | set(matchs["AwayTeam"]))
    position = {club: i for i, club in enumerate(clubs)}
    n = len(clubs)
    moyenne = np.zeros((n, 2))
    covariance = np.tile(np.eye(2) * p0, (n, 1, 1))
    dernier = np.full(n, np.nan)
    saison_club = np.zeros(n, dtype=int)
    venus = dixon_coles.nouveaux_venus(matchs)

    jours = (matchs["Date"] - matchs["Date"].min()).dt.days.to_numpy(dtype=float)
    dom = matchs["HomeTeam"].map(position).to_numpy()
    ext = matchs["AwayTeam"].map(position).to_numpy()
    x, y = matchs["FTHG"].to_numpy(dtype=float), matchs["FTAG"].to_numpy(dtype=float)
    saisons = matchs["Saison"].to_numpy()
    lam_pred, mu_pred = np.empty(len(matchs)), np.empty(len(matchs))
    avant = np.empty((len(matchs), 4))  # attaque et défense du club qui reçoit, puis de l'autre

    for k in range(len(matchs)):
        d, e, t, s = dom[k], ext[k], jours[k], saisons[k]
        for i in (d, e):
            if saison_club[i] != s:  # premier match du club dans cette saison
                if np.isnan(dernier[i]) or clubs[i] in venus[s]:
                    nouveau = clubs[i] in venus[s]
                    moyenne[i] = [nv_att, nv_def] if nouveau else [0.0, 0.0]
                    covariance[i] = np.eye(2) * p0
                    dernier[i] = t
                saison_club[i] = s
            covariance[i] = covariance[i] + np.eye(2) * tau2 * (t - dernier[i])
            dernier[i] = t

        m = np.concatenate([moyenne[d], moyenne[e]])
        avant[k] = m
        precision_prior = np.zeros((4, 4))
        precision_prior[:2, :2] = np.linalg.inv(covariance[d])
        precision_prior[2:, 2:] = np.linalg.inv(covariance[e])
        decalage = np.array([c + h, c])
        eta = decalage + _A @ m
        lam_pred[k], mu_pred[k] = np.exp(eta)

        z = m.copy()
        for _ in range(PAS_NEWTON):
            taux = np.exp(decalage + _A @ z)
            gradient = _A.T @ (np.array([x[k], y[k]]) - taux) - precision_prior @ (z - m)
            precision = _A.T @ (taux[:, None] * _A) + precision_prior
            z = z + np.linalg.solve(precision, gradient)
        taux = np.exp(decalage + _A @ z)
        posterieure = np.linalg.inv(_A.T @ (taux[:, None] * _A) + precision_prior)
        moyenne[d], moyenne[e] = z[:2], z[2:]
        covariance[d], covariance[e] = posterieure[:2, :2], posterieure[2:, 2:]

    avant_match = pd.DataFrame(avant, index=matchs.index, columns=["att_dom", "def_dom", "att_ext", "def_ext"])
    avant_match["lam"], avant_match["mu"] = lam_pred, mu_pred
    etat = Etat(clubs, moyenne, covariance, matchs["Date"].min(), dernier.copy(), c, h, rho, tau2, avant_match)
    return etat, lam_pred, mu_pred


def perte_log(matchs, lam, mu, rho):
    """Perte logarithmique des pronostics du filtre, hors première saison (rodage)."""
    proba = dixon_coles.probabilites_issues(lam, mu, rho)
    issue = matchs.sort_values("Date", kind="stable")["FTR"].map({"A": 0, "D": 1, "H": 2}).to_numpy()
    garde = matchs.sort_values("Date", kind="stable")["Saison"].to_numpy() != matchs["Saison"].min()
    return -np.log(proba[np.arange(len(issue)), issue])[garde].mean()


def regler(matchs, grille_tau2=GRILLE_TAU2, grille_p0=GRILLE_P0, grille_depart=GRILLE_DEPART):
    """Réglages dont le filtre prédit le mieux les matchs de l'historique, chacun avant de le voir.

    Recherche par étapes : TAU2 et P0 ensemble, puis le départ des nouveaux venus en
    attaque, puis en défense. Renvoie (réglages, paramètres Dixon-Coles).
    """
    statiques = dixon_coles.ajuster(matchs)
    n = len(statiques.clubs)

    def perte(tau2, p0, depart):
        _, lam, mu = filtrer(matchs, tau2, p0, statiques, depart)
        return perte_log(matchs, lam, mu, statiques.rho)

    depart = tuple(statiques.theta[2 * n + 2:2 * n + 4])
    tau2, p0 = min(((t, p) for t in grille_tau2 for p in grille_p0), key=lambda r: perte(*r, depart))
    if grille_depart:
        attaque = min(grille_depart, key=lambda a: perte(tau2, p0, (a, depart[1])))
        defense = min(grille_depart, key=lambda d: perte(tau2, p0, (attaque, d)))
        depart = (attaque, defense)
    return {"tau2": tau2, "p0": p0, "depart": depart}, statiques


def ajuster(matchs, reglages=None):
    """État des forces à la date du dernier match ; réglages (tau2, p0, depart) trouvés par regler s'ils manquent."""
    if reglages is None:
        reglages, statiques = regler(matchs)
    else:
        statiques = dixon_coles.ajuster(matchs)
    etat = filtrer(matchs, reglages["tau2"], reglages["p0"], statiques, reglages.get("depart"))[0]
    etat.reglages = reglages
    return etat


def probabilites_tirees(etat, a_jouer, nb, generateur):
    """Chances A, D, H des matchs à venir, une série par simulation : (nb, matchs, 3).

    a_jouer : HomeTeam, AwayTeam, Date. Pour chaque simulation, la force de chaque club
    est tirée au point d'arrêt, puis suit un mouvement brownien jusqu'à ses matchs.
    """
    position = {club: i for i, club in enumerate(etat.clubs)}
    jours = (a_jouer["Date"] - etat.origine).dt.days.to_numpy(dtype=float)
    forces = np.empty((nb, len(a_jouer), 2, 2))  # simulation, match, (dom, ext), (attaque, défense)
    for club in set(a_jouer["HomeTeam"]) | set(a_jouer["AwayTeam"]):
        i = position[club]
        siens = np.flatnonzero((a_jouer["HomeTeam"] == club).to_numpy() | (a_jouer["AwayTeam"] == club).to_numpy())
        siens = siens[np.argsort(jours[siens], kind="stable")]
        depart = generateur.multivariate_normal(etat.moyenne[i], etat.covariance[i], size=nb)
        ecarts = np.diff(np.concatenate([[etat.dernier_match[i]], jours[siens]]))
        pas = generateur.normal(size=(nb, len(siens), 2)) * np.sqrt(etat.tau2 * np.maximum(ecarts, 0))[None, :, None]
        trajectoire = depart[:, None, :] + np.cumsum(pas, axis=1)
        a_domicile = (a_jouer["HomeTeam"].to_numpy()[siens] == club)
        forces[:, siens[a_domicile], 0, :] = trajectoire[:, a_domicile]
        forces[:, siens[~a_domicile], 1, :] = trajectoire[:, ~a_domicile]
    lam = np.exp(etat.constante + etat.avantage + forces[..., 0, 0] - forces[..., 1, 1])
    mu = np.exp(etat.constante + forces[..., 1, 0] - forces[..., 0, 1])
    return dixon_coles.probabilites_issues(lam, mu, etat.rho)


def probabilites(etat, affiches_dom, affiches_ext):
    """Chances A, D, H avec les forces moyennes du jour (sans incertitude ni évolution)."""
    position = {club: i for i, club in enumerate(etat.clubs)}
    dom = np.array([position[c] for c in affiches_dom])
    ext = np.array([position[c] for c in affiches_ext])
    lam = np.exp(etat.constante + etat.avantage + etat.moyenne[dom, 0] - etat.moyenne[ext, 1])
    mu = np.exp(etat.constante + etat.moyenne[ext, 0] - etat.moyenne[dom, 1])
    return dixon_coles.probabilites_issues(lam, mu, etat.rho)
