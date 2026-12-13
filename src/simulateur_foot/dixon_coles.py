"""Modèle de Dixon et Coles (1997) : une attaque et une défense par club.

Les buts de chaque équipe suivent une loi de Poisson :

    buts du club qui reçoit    ~ Poisson(λ),  log λ = c + avantage + attaque[dom] − défense[ext]
    buts du club qui se déplace ~ Poisson(μ),  log μ = c + attaque[ext] − défense[dom]

Un club qui ne jouait pas dans le championnat la saison précédente (promu, ou relégué
de la division supérieure en Ligue 2) reçoit en plus, pendant cette saison-là, un effet
« nouveau venu » en attaque et en défense. Ces deux effets sont appris sur les nouveaux
venus des saisons passées, championnat par championnat : ils fixent le point de départ
des nouveaux venus de la saison en cours, dont on ne sait presque rien en août.

La correction de Dixon et Coles (paramètre ρ) ajuste les quatre petits scores 0-0, 1-0,
0-1 et 1-1, que deux lois de Poisson indépendantes représentent mal (trop peu de nuls).

Les paramètres sont estimés par maximum de vraisemblance, avec deux ajouts :
- chaque match pèse exp(−ξ × son ancienneté en jours) : les vieux matchs comptent moins ;
- une pénalité ridge (loi a priori normale, d'écart-type SIGMA) ramène attaques et
  défenses vers 0 : sans elle, un club qui n'a joué que cinq matchs (un promu en début
  de saison) aurait des paramètres extrêmes.

ξ et σ peuvent être choisis automatiquement (regler) : on les essaie sur la saison
précédente, coupée au même nombre de journées, et on garde ceux qui prédisent le mieux
ses matchs restants (perte logarithmique). Seul le passé sert au réglage.

Les paramètres sont statiques : le modèle ne sait pas que les forces bougent pendant
la saison (c'est ce qu'ajoute le modèle dynamique de Rue et Salvesen). Leur incertitude
d'estimation est approchée par la loi normale de Laplace (inverse de la hessienne).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

XI = 0.002        # par jour : le poids d'un match est divisé par deux en 347 jours
SIGMA = 0.5       # écart-type a priori des attaques et défenses, en log des buts
# Valeurs essayées par regler(), sur la saison précédente au même moment de la saison
GRILLE_XI = (0.001, 0.002, 0.004)
GRILLE_SIGMA = (0.3, 0.5)
RHO_MAX = 0.2
MAX_BUTS = 10     # au-delà, probabilité négligeable


@dataclass
class Parametres:
    """Paramètres estimés. Vecteur complet : attaques, défenses, c, avantage, effets nouveau venu, ρ."""

    clubs: list
    nouveaux: set           # nouveaux venus de la dernière saison des matchs
    theta: np.ndarray
    covariance: np.ndarray | None = None

    @property
    def rho(self):
        return self.theta[-1]

    def attaque(self):
        return pd.Series(self.theta[:len(self.clubs)], index=self.clubs)

    def defense(self):
        n = len(self.clubs)
        return pd.Series(self.theta[n:2 * n], index=self.clubs)


def _tau_log(x, y, lam, mu, rho):
    """log τ et ses dérivées par rapport à log λ, log μ et ρ, pour chaque match."""
    tau = np.ones_like(lam)
    d_lam, d_mu, d_rho = np.zeros_like(lam), np.zeros_like(lam), np.zeros_like(lam)
    c00, c01, c10, c11 = (x == 0) & (y == 0), (x == 0) & (y == 1), (x == 1) & (y == 0), (x == 1) & (y == 1)
    tau[c00] = 1 - lam[c00] * mu[c00] * rho
    tau[c01] = 1 + lam[c01] * rho
    tau[c10] = 1 + mu[c10] * rho
    tau[c11] = 1 - rho
    tau = np.maximum(tau, 1e-10)
    d_lam[c00] = d_mu[c00] = -lam[c00] * mu[c00] * rho / tau[c00]
    d_rho[c00] = -lam[c00] * mu[c00] / tau[c00]
    d_lam[c01] = lam[c01] * rho / tau[c01]
    d_rho[c01] = lam[c01] / tau[c01]
    d_mu[c10] = mu[c10] * rho / tau[c10]
    d_rho[c10] = mu[c10] / tau[c10]
    d_rho[c11] = -1 / tau[c11]
    return np.log(tau), d_lam, d_mu, d_rho


def _objectif(theta, dom, ext, nv_dom, nv_ext, x, y, poids, n, sigma):
    """Log-vraisemblance pondérée et pénalisée, changée de signe, et son gradient.

    nv_dom, nv_ext : 1 si le club est nouveau venu la saison du match, sinon 0.
    """
    att, dfs = theta[:n], theta[n:2 * n]
    c, h, nv_att, nv_def, rho = theta[2 * n:]
    log_lam = c + h + att[dom] + nv_att * nv_dom - dfs[ext] - nv_def * nv_ext
    log_mu = c + att[ext] + nv_att * nv_ext - dfs[dom] - nv_def * nv_dom
    lam, mu = np.exp(log_lam), np.exp(log_mu)
    log_tau, t_lam, t_mu, t_rho = _tau_log(x, y, lam, mu, rho)
    vraisemblance = poids * (x * log_lam - lam + y * log_mu - mu + log_tau)
    valeur = -vraisemblance.sum() + ((att ** 2).sum() + (dfs ** 2).sum()) / (2 * sigma ** 2)

    g_lam = poids * (x - lam + t_lam)  # dérivée par rapport à log λ
    g_mu = poids * (y - mu + t_mu)
    gradient = np.zeros_like(theta)
    gradient[:n] = -(np.bincount(dom, g_lam, n) + np.bincount(ext, g_mu, n)) + att / sigma ** 2
    gradient[n:2 * n] = (np.bincount(ext, g_lam, n) + np.bincount(dom, g_mu, n)) + dfs / sigma ** 2
    gradient[2 * n] = -(g_lam.sum() + g_mu.sum())
    gradient[2 * n + 1] = -g_lam.sum()
    gradient[2 * n + 2] = -(g_lam @ nv_dom + g_mu @ nv_ext)
    gradient[2 * n + 3] = g_lam @ nv_ext + g_mu @ nv_dom
    gradient[2 * n + 4] = -(poids * t_rho).sum()
    return valeur, gradient


def nouveaux_venus(matchs):
    """Pour chaque saison des matchs, les clubs absents de la saison précédente (aucun la première)."""
    saisons = sorted(matchs["Saison"].unique())
    clubs = {s: set(matchs.loc[matchs["Saison"] == s, "HomeTeam"]) | set(matchs.loc[matchs["Saison"] == s, "AwayTeam"])
             for s in saisons}
    return {s: (clubs[s] - clubs[p] if p is not None else set())
            for p, s in zip([None] + saisons[:-1], saisons)}


def ajuster(matchs, xi=XI, sigma=SIGMA, incertitude=False):
    """Estime les paramètres sur des matchs joués (colonnes HomeTeam, AwayTeam, FTHG, FTAG, Date, Saison).

    Le poids de chaque match dépend de son ancienneté par rapport au dernier match fourni.
    incertitude=True calcule aussi la covariance de Laplace (un peu plus lent).
    """
    clubs = sorted(set(matchs["HomeTeam"]) | set(matchs["AwayTeam"]))
    position = {club: i for i, club in enumerate(clubs)}
    n = len(clubs)
    dom = matchs["HomeTeam"].map(position).to_numpy()
    ext = matchs["AwayTeam"].map(position).to_numpy()
    venus = nouveaux_venus(matchs)
    nv_dom = np.array([club in venus[s] for club, s in zip(matchs["HomeTeam"], matchs["Saison"])], dtype=float)
    nv_ext = np.array([club in venus[s] for club, s in zip(matchs["AwayTeam"], matchs["Saison"])], dtype=float)
    x = matchs["FTHG"].to_numpy(dtype=float)
    y = matchs["FTAG"].to_numpy(dtype=float)
    anciennete = (matchs["Date"].max() - matchs["Date"]).dt.days.to_numpy(dtype=float)
    poids = np.exp(-xi * anciennete)

    depart = np.zeros(2 * n + 5)
    depart[2 * n] = np.log(max(y.mean(), 0.1))
    depart[2 * n + 1] = np.log(max(x.mean(), 0.1)) - depart[2 * n]
    bornes = [(None, None)] * (2 * n + 4) + [(-RHO_MAX, RHO_MAX)]
    arguments = (dom, ext, nv_dom, nv_ext, x, y, poids, n, sigma)
    theta = minimize(_objectif, depart, args=arguments, jac=True, method="L-BFGS-B", bounds=bornes,
                     options={"maxiter": 2000}).x

    covariance = np.linalg.inv(_hessienne(theta, arguments)) if incertitude else None
    return Parametres(clubs, venus[max(venus)], theta, covariance)


def regler(historique, grille_xi=GRILLE_XI, grille_sigma=GRILLE_SIGMA):
    """(ξ, σ) qui prédisent le mieux la fin de la saison précédente, coupée au même moment.

    La dernière saison de l'historique est celle en cours ; si elle n'a pas de saison
    complète avant elle (avec au moins une saison d'historique), on garde XI et SIGMA.
    """
    saisons = sorted(historique["Saison"].unique())
    if len(saisons) < 3:
        return XI, SIGMA
    en_cours, precedente = historique[historique["Saison"] == saisons[-1]], saisons[-2]
    clubs_en_cours = set(en_cours["HomeTeam"]) | set(en_cours["AwayTeam"])
    journee = round(2 * len(en_cours) / len(clubs_en_cours))
    passe = historique[historique["Saison"] == precedente].sort_values("Date", kind="stable")
    clubs_passe = set(passe["HomeTeam"]) | set(passe["AwayTeam"])
    coupure = journee * len(clubs_passe) // 2
    avant = pd.concat([historique[historique["Saison"] < precedente], passe.iloc[:coupure]])
    a_predire = passe.iloc[coupure:]
    issue = a_predire["FTR"].map({"A": 0, "D": 1, "H": 2}).to_numpy()

    meilleur, meilleure_perte = (XI, SIGMA), np.inf
    for xi in grille_xi:
        for sigma in grille_sigma:
            proba = probabilites(ajuster(avant, xi, sigma), a_predire["HomeTeam"], a_predire["AwayTeam"])
            perte = -np.log(proba[np.arange(len(issue)), issue]).mean()
            if perte < meilleure_perte:
                meilleur, meilleure_perte = (xi, sigma), perte
    return meilleur


def _hessienne(theta, arguments, pas=1e-5):
    """Hessienne de l'objectif par différences finies du gradient (exact), symétrisée."""
    taille = len(theta)
    hessienne = np.empty((taille, taille))
    for i in range(taille):
        decale = np.zeros(taille)
        decale[i] = pas
        hessienne[i] = (_objectif(theta + decale, *arguments)[1] - _objectif(theta - decale, *arguments)[1]) / (2 * pas)
    hessienne = (hessienne + hessienne.T) / 2
    # Garantit une matrice définie positive (ρ peut être en butée)
    valeurs, vecteurs = np.linalg.eigh(hessienne)
    return (vecteurs * np.maximum(valeurs, 1e-6)) @ vecteurs.T


def buts_attendus(parametres, theta, affiches_dom, affiches_ext):
    """λ et μ de chaque affiche (noms de clubs) ; theta (…, taille) permet plusieurs jeux de paramètres."""
    position = {club: i for i, club in enumerate(parametres.clubs)}
    dom = np.array([position[c] for c in affiches_dom])
    ext = np.array([position[c] for c in affiches_ext])
    nv_dom = np.array([c in parametres.nouveaux for c in affiches_dom], dtype=float)
    nv_ext = np.array([c in parametres.nouveaux for c in affiches_ext], dtype=float)
    n = len(parametres.clubs)
    att, dfs = theta[..., :n], theta[..., n:2 * n]
    c, h, nv_att, nv_def = (theta[..., 2 * n + i, None] for i in range(4))
    lam = np.exp(c + h + att[..., dom] + nv_att * nv_dom - dfs[..., ext] - nv_def * nv_ext)
    mu = np.exp(c + att[..., ext] + nv_att * nv_ext - dfs[..., dom] - nv_def * nv_dom)
    return lam, mu


def _poisson(moyenne):
    """Probabilités de 0 à MAX_BUTS buts : tableau (…, MAX_BUTS + 1)."""
    k = np.arange(MAX_BUTS + 1)
    log_fact = np.cumsum(np.log(np.maximum(k, 1)))
    return np.exp(k * np.log(moyenne[..., None]) - moyenne[..., None] - log_fact)


def probabilites_issues(lam, mu, rho):
    """Chances A, D, H (dernier axe), correction de Dixon-Coles comprise, sans construire la grille."""
    p_dom, p_ext = _poisson(lam), _poisson(mu)
    cumul_ext = np.cumsum(p_ext, axis=-1)
    rho = np.asarray(rho)[..., None] if np.ndim(rho) else rho
    # H : le club qui reçoit marque x, l'autre moins de x
    dom_gagne = (p_dom[..., 1:] * cumul_ext[..., :-1]).sum(axis=-1)
    nul = (p_dom * p_ext).sum(axis=-1)
    ext_gagne = 1 - dom_gagne - nul
    # Correction des quatre petits scores
    p00, p01 = p_dom[..., 0] * p_ext[..., 0], p_dom[..., 0] * p_ext[..., 1]
    p10, p11 = p_dom[..., 1] * p_ext[..., 0], p_dom[..., 1] * p_ext[..., 1]
    nul = nul - p00 * lam * mu * rho - p11 * rho
    ext_gagne = ext_gagne + p01 * lam * rho
    dom_gagne = dom_gagne + p10 * mu * rho
    proba = np.clip(np.stack([ext_gagne, nul, dom_gagne], axis=-1), 1e-9, None)
    return proba / proba.sum(axis=-1, keepdims=True)


def probabilites(parametres, affiches_dom, affiches_ext):
    """Chances A, D, H de chaque affiche (noms de clubs), avec les paramètres estimés."""
    lam, mu = buts_attendus(parametres, parametres.theta, affiches_dom, affiches_ext)
    return probabilites_issues(lam, mu, parametres.rho)


def probabilites_tirees(parametres, affiches_dom, affiches_ext, nb, generateur):
    """Une série de chances A, D, H par jeu de paramètres tiré dans la loi de Laplace : (nb, matchs, 3)."""
    thetas = generateur.multivariate_normal(parametres.theta, parametres.covariance, size=nb, method="eigh")
    thetas[:, -1] = np.clip(thetas[:, -1], -RHO_MAX, RHO_MAX)
    lam, mu = buts_attendus(parametres, thetas, affiches_dom, affiches_ext)
    return probabilites_issues(lam, mu, thetas[:, -1])
