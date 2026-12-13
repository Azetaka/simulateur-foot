"""Éléments communs aux onglets de l'interface : couleurs, styles, petits composants et
données mises en cache (une fonction par calcul, rejouée seulement si les résultats changent).
"""


import numpy as np
import pandas as pd
import streamlit as st

from simulateur_foot import calendrier_saison
from simulateur_foot import joueurs as stats_joueurs
from simulateur_foot import prevision
from simulateur_foot import pronostics as suivi_pronostics
from simulateur_foot.championnats import CHAMPIONNATS
from simulateur_foot.collecte_resultats import (
    FICHIER,
    charger_prochains_matchs,
    mettre_a_jour,
)
from simulateur_foot.logos import url as logos_url
from simulateur_foot.modele import (
    RESULTATS,
    SAISON_TEST,
    SAISONS_ENTRAINEMENT,
    pertes_brier,
    pertes_log,
    proba_frequences,
    selection,
)
from simulateur_foot.prediction import SAISON_EN_COURS
from simulateur_foot.simulation import (
    classement,
    matchs_restants,
    points_attendus,
    resume,
)

# Jetons de couleur. Données : palette validée pour les daltoniens (domicile, nul, extérieur).
THEMES = {
    "light": {
        "H": "#2a78d6", "D": "#8b8f88", "A": "#e08a1e",
        "seq": ["#e3eede", "#9ec5f4", "#2a78d6", "#104281"],
        "fond": "#EAF2E6", "carte": "#F8FBF5", "bord": "#CBDDC3",
        "encre": "#0F1F14", "encre2": "#4A5D4F", "accent": "#1B7A3A", "accent_doux": "#D8EBD3",
        "accent_fonce": "#14602d", "bord_doux": "#DCE8D6", "trait_zone": "#7FAF8C", "blanc": "#FFFFFF",
        "vert_jauge": "#9FD0AE", "orange_jauge": "#F2C08A", "orange_doux": "#FBE3C8", "orange_texte": "#7A3F05",
        "zone_neutre": "#E3ECDF", "zone_haut": "#CDE6D3", "zone_bas": "#F7D9B5", "gris": "#8b8f88",
    },
    "dark": {
        "H": "#3987e5", "D": "#8f948d", "A": "#f0a23a",
        "seq": ["#15271b", "#184f95", "#3987e5", "#9ec5f4"],
        "fond": "#0C1710", "carte": "#13231A", "bord": "#24392B",
        "encre": "#E8F1EA", "encre2": "#9DB2A3", "accent": "#3FBF63", "accent_doux": "#16301F",
        "accent_fonce": "#7FE09A", "bord_doux": "#1E3326", "trait_zone": "#3E6B4B", "blanc": "#182B1F",
        "vert_jauge": "#2D6B40", "orange_jauge": "#8A5A22", "orange_doux": "#4A3216", "orange_texte": "#F6C58E",
        "zone_neutre": "#1A2C20", "zone_haut": "#24472F", "zone_bas": "#4A3216", "gris": "#8f948d",
    },
}
NOMS_ISSUES = {"H": "Victoire à domicile", "D": "Match nul", "A": "Victoire à l'extérieur"}
FORME = {"V": "Victoire", "N": "Nul", "D": "Défaite"}
JOURS = ["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."]

CSS = """
<style>
  [data-testid="stMainBlockContainer"] { max-width: 1200px; padding: 1.2rem 1.25rem 3rem; }
  .stApp { font-variant-numeric: tabular-nums; }
  /* Onglets de rubriques, comme la barre de la maquette */
  [data-testid="stTabs"] [role="tablist"] { gap: 1.4rem; border-bottom: 1px solid __bord__; }
  [data-testid="stTabs"] [role="tab"] p { font-size: 1.06rem; }
  [data-testid="stTabs"] [role="tab"][aria-selected="true"] p { font-weight: 600; color: __accent__; }
  .bandeau { display: flex; align-items: center; justify-content: space-between; gap: 1rem;
             border-radius: 10px; padding: 1.35rem 1.6rem; color: #fff;
             background: repeating-linear-gradient(90deg, #14602d 0 64px, #17702f 64px 128px); }
  .bandeau .sur-titre { color: #BDE8C7; font-weight: 600; font-size: .75rem;
                        letter-spacing: .12em; text-transform: uppercase; }
  .bandeau h1 { font-family: 'Barlow Condensed', sans-serif; font-size: 3.25rem; line-height: 1;
                margin: .25rem 0 0; padding: 0; text-transform: uppercase; color: #fff; }
  .bandeau p { margin: .4rem 0 0; color: #E3F3E6; font-size: .95rem; }
  .bandeau .ecusson-ligue { flex: none; width: 4.75rem; height: 4.75rem; object-fit: contain; padding: .55rem;
                            box-sizing: border-box; background: #fff; border-radius: 50%; }
  .ecusson { width: 1.75rem; height: 1.75rem; object-fit: contain; flex: none; }
  .accroche { max-width: 50rem; margin: .4rem 0 .9rem; }
  .accroche h2 { font-family: 'Barlow Condensed', sans-serif; font-size: 2.4rem; font-weight: 700;
                 line-height: 1.05; margin: 0; padding: 0; color: __encre__; }
  .accroche p { margin: .5rem 0 0; font-size: 1.12rem; line-height: 1.55; color: __encre2__; }
  .accroche p b { color: __encre__; }
  .carte { background: __carte__; border: 1px solid __bord__; border-radius: 10px; }
  .titre-carte { font-family: 'Barlow Condensed', sans-serif; font-size: 1.65rem; font-weight: 700;
                 margin: 0 0 .5rem; color: __encre__; line-height: 1.1; }
  .note { font-size: .88rem; line-height: 1.55; color: __encre2__; margin: .6rem 0 0; max-width: 54rem; }
  /* Classement avec les chances de fin de saison */
  .tableau { overflow: hidden; }
  .ligne { display: grid; align-items: center; column-gap: .75rem; padding: .35rem 1rem; min-height: 3.1rem;
           box-sizing: border-box; border-top: 1px solid __bord_doux__; font-size: 1rem; color: __encre__;
           grid-template-columns: 1.75rem 1.9rem minmax(0, 1.4fr) 2.5rem 8.25rem repeat(3, minmax(0, 1fr)); }
  .ligne.tete { background: __accent_doux__; font-size: .82rem; font-weight: 600; color: __encre2__;
                min-height: 0; padding: .75rem 1rem; border-top: 0; }
  .ligne.limite { border-top-color: __trait_zone__; }
  .ligne .rang { font-weight: 600; color: __encre2__; }
  .ligne .nom { font-weight: 600; min-width: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .ligne .pts { text-align: right; font-weight: 700; }
  .ligne .droite { text-align: right; }
  .jauge { position: relative; height: 1.75rem; border-radius: 4px; overflow: hidden; background: __fond__; }
  .jauge i { position: absolute; left: 0; top: 0; bottom: 0; background: __vert_jauge__; }
  .jauge.bas i { background: __orange_jauge__; }
  .jauge span { position: relative; height: 1.75rem; display: flex; align-items: center; justify-content: flex-end;
                padding-right: .5rem; }
  .jauge.fort span { font-weight: 700; }
  .forme { display: flex; gap: 4px; }
  .forme i { font-style: normal; width: 1.25rem; height: 1.25rem; box-sizing: border-box; border-radius: 3px;
             font-size: .7rem; font-weight: 700; display: inline-flex; align-items: center; justify-content: center;
             border: 1px solid __encre__; color: __encre__; background: __blanc__; }
  .forme i.V { background: __encre__; color: __fond__; }
  .forme i.D { color: __encre2__; border-style: dashed; }
  .forme.grand i { width: 1.5rem; height: 1.5rem; font-size: .75rem; }
  /* Forces du moment */
  .forces { padding: 1rem; display: flex; flex-direction: column; gap: .4rem; }
  .force { display: grid; align-items: center; column-gap: .75rem; min-height: 2.1rem; font-size: .95rem;
           grid-template-columns: 1.75rem 1.9rem minmax(7rem, 11rem) minmax(0, 1fr) 4rem; color: __encre__; }
  .force .rang { font-weight: 600; color: __encre2__; }
  .force .nom { font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .force .nom small { display: block; font-weight: 400; font-size: .75rem; color: __encre2__; }
  .force .piste { display: flex; align-items: center; gap: .5rem; min-width: 0; }
  .force .piste i { height: 1rem; background: __accent__; border-radius: 2px; flex: none; }
  .force .piste b { font-weight: 700; }
  .badge { justify-self: end; min-width: 2.75rem; text-align: center; padding: .2rem .4rem; border-radius: 4px;
           font-size: .82rem; font-weight: 700; background: __fond__; color: __encre2__; }
  .badge.haut { background: __accent__; color: #fff; }
  .badge.bas { background: __orange_doux__; color: __orange_texte__; }
  /* Listes (buteurs, matchs d'un club) */
  .bloc { padding: 1.1rem 1.25rem; }
  .entete-bloc { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline;
                 gap: .3rem 1.2rem; }
  .rangee { display: flex; flex-wrap: wrap; align-items: baseline; gap: .15rem 1rem; padding: .6rem 0;
            border-top: 1px solid __bord_doux__; color: __encre__; }
  .rangee .n { flex: 0 0 1.4rem; font-weight: 600; color: __encre2__; }
  .rangee .qui { flex: 1 1 12rem; font-size: 1rem; }
  .rangee .qui span, .rangee .gris { color: __encre2__; }
  .rangee .combien { flex: 0 0 auto; }
  .rangee .projection { flex: 0 0 15rem; font-size: .93rem; color: __encre2__; }
  .rangee .projection b { color: __encre__; }
  .match-club { display: grid; align-items: center; gap: .75rem; padding: .55rem 0;
                border-top: 1px solid __bord_doux__; font-size: 1rem; color: __encre__;
                grid-template-columns: 3.2rem 1.6rem minmax(0, 1fr) auto; }
  .match-club .date, .match-club .lieu { font-size: .85rem; color: __encre2__; }
  .match-club .ecusson { width: 1.5rem; height: 1.5rem; }
  .match-club .chance { display: flex; align-items: center; gap: .4rem; justify-content: flex-end; }
  .match-club .chance i { width: 2.75rem; height: .5rem; background: __bord_doux__; border-radius: 4px; overflow: hidden; }
  .match-club .chance i i { display: block; height: .5rem; background: __accent__; border-radius: 0; }
  /* Prochaine journée */
  .legende { display: flex; flex-wrap: wrap; gap: .4rem 1.25rem; font-size: .88rem; color: __encre2__;
             margin: 0 0 .8rem; }
  .legende span { display: inline-flex; align-items: center; gap: .5rem; }
  .legende i { width: .875rem; height: .875rem; border-radius: 3px; display: inline-block; }
  .cartes-matchs { display: grid; grid-template-columns: repeat(auto-fill, minmax(min(19rem, 100%), 1fr)); gap: .75rem; }
  .carte-match { display: flex; flex-direction: column; gap: .6rem; padding: .85rem 1rem; }
  .carte-match.choisi { background: __accent_doux__; border: 2px solid __accent__; padding: calc(.85rem - 1px) calc(1rem - 1px); }
  .carte-match .haut { display: flex; justify-content: space-between; align-items: baseline; gap: .6rem; }
  .carte-match .affiche { font-family: 'Barlow Condensed', sans-serif; font-size: 1.35rem; font-weight: 700;
                          color: __encre__; line-height: 1.1; }
  .carte-match .quand { font-size: .8rem; color: __encre2__; white-space: nowrap; }
  .carte-match .favori { font-size: .88rem; color: __encre2__; }
  .carte-match .favori b { color: __encre__; }
  .issues { display: flex; height: 1.75rem; border-radius: 5px; overflow: hidden; font-size: .8rem; font-weight: 700; }
  .issues div { display: flex; align-items: center; justify-content: center; overflow: hidden; white-space: nowrap; }
  .detail-match { border: 2px solid __accent__; border-radius: 12px; padding: 1.35rem; display: flex;
                  flex-direction: column; gap: 1rem; background: __carte__; }
  .detail-match h3 { font-family: 'Barlow Condensed', sans-serif; font-size: 2rem; font-weight: 700; margin: 0;
                     padding: 0; color: __encre__; line-height: 1.05; }
  .detail-match .phrase { margin: 0; font-size: 1.12rem; line-height: 1.5; color: __encre__; }
  .deux-clubs { display: grid; grid-template-columns: repeat(auto-fit, minmax(15rem, 1fr)); gap: .75rem; }
  .carte-club { background: __blanc__; border: 1px solid __bord__; border-radius: 10px; padding: .85rem;
                display: flex; align-items: center; gap: .85rem; color: __encre__; }
  .carte-club .ecusson { width: 2.75rem; height: 2.75rem; }
  .carte-club .role { font-size: .8rem; color: __encre2__; }
  .carte-club .nom { font-size: 1.12rem; font-weight: 700; }
  .carte-club .infos { font-size: .88rem; color: __encre2__; margin-bottom: .25rem; }
  .petit-titre { font-size: .8rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase;
                 color: __encre2__; margin-bottom: .5rem; }
  .scores { display: flex; flex-wrap: wrap; gap: .5rem; }
  .scores span { display: inline-flex; align-items: baseline; gap: .5rem; padding: .6rem .9rem; border-radius: 8px;
                 background: __blanc__; border: 1px solid __bord__; color: __encre2__; font-size: .82rem; }
  .scores span b { font-family: 'Barlow Condensed', sans-serif; font-size: 1.5rem; color: __encre__; }
  .scores span.premier { background: __accent_doux__; border-color: __accent__; }
  .tirage { font-size: 1.06rem; color: __encre__; }
  /* Mon club */
  .fiche { display: flex; flex-wrap: wrap; align-items: center; gap: 1rem 1.25rem; padding: 1.25rem 1.4rem; }
  .fiche .ecusson { width: 4.5rem; height: 4.5rem; }
  .fiche .milieu { flex: 1 1 20rem; min-width: 0; }
  .fiche h2 { font-family: 'Barlow Condensed', sans-serif; font-size: 2.75rem; font-weight: 700; line-height: 1;
              margin: 0; padding: 0; text-transform: uppercase; color: __encre__; }
  .fiche .infos { font-size: 1rem; color: __encre2__; margin-top: .35rem; }
  .fiche .infos b { color: __encre__; }
  .fiche .cote { display: flex; flex-direction: column; align-items: flex-end; gap: .4rem; }
  .etiquette { font-size: .75rem; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: __encre2__; }
  .tuiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(12.5rem, 1fr)); gap: .75rem; margin: 1rem 0; }
  .tuile { padding: 1rem 1.1rem; }
  .tuile.forte { background: __accent_doux__; border: 2px solid __accent__; padding: calc(1rem - 1px) calc(1.1rem - 1px); }
  .tuile.forte .etiquette, .tuile.forte .valeur { color: __accent_fonce__; }
  .tuile .valeur { font-family: 'Barlow Condensed', sans-serif; font-size: 2.5rem; font-weight: 700; line-height: 1.1;
                   color: __encre__; }
  .tuile .detail { font-size: .82rem; color: __encre2__; }
  .places { display: grid; gap: 3px; margin-top: .5rem; }
  .places > div { display: flex; flex-direction: column; align-items: center; gap: .25rem; }
  .places .repere { height: 1.1rem; font-size: .7rem; font-weight: 700; color: __encre__; white-space: nowrap; }
  .places .case { width: 100%; height: 2.75rem; display: flex; align-items: center; justify-content: center;
                  font-size: .88rem; border-radius: 6px; color: __encre2__; background: __zone_neutre__; }
  .places .case.haut { background: __zone_haut__; }
  .places .case.bas { background: __zone_bas__; }
  .places .case.dans { background: __accent__; color: #fff; font-weight: 700; border-radius: 0; }
  .places .case.debut { border-radius: 8px 0 0 8px; }
  .places .case.fin { border-radius: 0 8px 8px 0; }
  .places .case.debut.fin { border-radius: 8px; }
  .places .case.ici { box-shadow: 0 0 0 3px __carte__, 0 0 0 5px __encre__; }
  .legende-places { display: flex; flex-wrap: wrap; gap: .35rem 1.1rem; margin-top: .4rem; font-size: .82rem;
                    color: __encre2__; }
  .legende-places span { display: inline-flex; align-items: center; gap: .4rem; }
  .legende-places i { width: .875rem; height: .875rem; border-radius: 3px; display: inline-block; }
  .deux-colonnes { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(21rem, 100%), 1fr)); gap: 1.25rem;
                   align-items: start; margin: 1rem 0; }
  /* Comment ça marche */
  ol.etapes { list-style: none; margin: 0 0 1.5rem !important; padding: 0 !important; display: flex; flex-direction: column; gap: .75rem;
            max-width: 51rem; }
  .etapes li { margin: 0 !important; display: flex; gap: 1rem; padding: 1.1rem 1.25rem; color: __encre__; }
  .etapes .num { flex: 0 0 2.25rem; width: 2.25rem; height: 2.25rem; border-radius: 50%; background: __accent__;
                 color: #fff; display: inline-flex; align-items: center; justify-content: center; font-weight: 700; }
  .etapes b { font-size: 1.12rem; }
  .etapes p { margin: .25rem 0 0; font-size: 1rem; line-height: 1.55; color: __encre2__; }
  .texte { max-width: 51rem; font-size: 1.06rem; line-height: 1.55; color: __encre2__; }
  .texte h2 { font-family: 'Barlow Condensed', sans-serif; font-size: 2.1rem; font-weight: 700; color: __encre__;
              margin: 1.6rem 0 .5rem; padding: 0; }
  .texte b { color: __encre__; }
  .comparaison { padding: 1.25rem; display: flex; flex-direction: column; gap: .6rem; margin: .75rem 0; }
  .comparaison > div { display: grid; grid-template-columns: minmax(7.5rem, 14rem) minmax(0, 1fr) 3.25rem;
                       align-items: center; gap: .75rem; font-size: 1rem; color: __encre__; }
  .comparaison .piste { height: 1.4rem; background: __fond__; border-radius: 4px; overflow: hidden; }
  .comparaison .piste i { display: block; height: 1.4rem; background: __gris__; }
  .comparaison .nous .piste i { background: __accent__; }
  .comparaison .nous { font-weight: 700; }
  .comparaison span:last-child { text-align: right; }
  .pied { margin-top: 2rem; padding-top: 1rem; border-top: 1px solid __bord__; display: flex; flex-wrap: wrap;
          gap: .5rem 1.5rem; font-size: .88rem; color: __encre2__; }
  .pied a { color: __accent__; font-weight: 600; }
  @media (max-width: 760px) {
    .ligne { grid-template-columns: 1.25rem 1.6rem minmax(0, 1.2fr) 1.9rem repeat(3, minmax(0, 1fr));
             column-gap: .4rem; padding: .35rem .6rem; font-size: .9rem; }
    .ligne .col-forme { display: none; }
    .long { display: none; }
    .force { grid-template-columns: 1.25rem 1.6rem minmax(5rem, 7rem) minmax(0, 1fr) 3.25rem; column-gap: .4rem; }
    .bandeau h1 { font-size: 2.4rem; }
    .bandeau .ecusson-ligue { width: 3.5rem; height: 3.5rem; }
    .accroche h2 { font-size: 1.9rem; }
    .places .case { height: 2.1rem; font-size: .72rem; }
    .fiche .cote { align-items: flex-start; }
  }
  @media (min-width: 761px) { .court { display: none; } }
</style>
"""


# ---------- Mise en forme des nombres ----------

def nom_saison(saison):
    """2627 → 2026-27."""
    texte = str(saison)
    return f"20{texte[:2]}-{texte[2:]}"


def decimal(x, chiffres=3, signe=False):
    """Nombre à virgule, à la française."""
    return f"{x:{'+' if signe else ''}.{chiffres}f}".replace(".", ",")


def pourcent(x):
    return f"{x:.0%}".replace("%", " %")


def rang(n):
    """1 → 1ᵉʳ, 6 → 6ᵉ."""
    return f"{n}ᵉʳ" if n == 1 else f"{n}ᵉ"


def buts(valeur, signe=True):
    """Un nombre de buts au dixième, avec son signe : « +0,8 »."""
    return decimal(round(valeur, 1) + 0.0, 1, signe=signe)  # + 0.0 : jamais « -0,0 »


def chance(x):
    """Une probabilité pour un tableau : « – » si nulle, « < 1 % » si minuscule."""
    if x == 0:
        return "–"
    if x < 0.01:
        return "< 1 %"
    return "> 99 %" if 0.99 < x < 1 else pourcent(x)


def date_courte(date, heure=None):
    """« sam. 28/11 · 20:45 »."""
    texte = f"{JOURS[date.dayofweek]} {date:%d/%m}"
    return f"{texte} · {heure}" if isinstance(heure, str) and heure else texte


# ---------- Petits composants ----------

def forme_html(lettres, grand=False):
    """Les derniers résultats en pastilles V, N, D."""
    pastilles = "".join(f'<i class="{r}" title="{FORME[r]}">{r}</i>' for r in lettres)
    mots = ", ".join(FORME[r].lower() for r in lettres)
    return f'<span class="forme{" grand" if grand else ""}" aria-label="Derniers matchs : {mots}">{pastilles}</span>'


def pied(sources="Résultats : football-data.co.uk · joueurs : ESPN"):
    st.html(f'<div class="pied"><span>Comment ça marche et est-ce fiable : onglet « Comment ça marche ».</span>'
            f'<span>{sources}</span></div>')


def ecusson(chemin, classe="ecusson", alt=""):
    return f'<img class="{classe}" src="{logos_url(chemin)}" alt="{alt}">' if chemin.exists() else ""


# ---------- Données (mises en cache) ----------
# Chaque fonction reçoit le code du championnat et la « version » du fichier de
# résultats (sa date de modification) : une mise à jour vide le cache d'elle-même.

SEUIL_HEURES = 12  # au-delà, la saison en cours est retéléchargée au lancement


def version_donnees():
    return FICHIER.stat().st_mtime


@st.cache_resource
def donnees(code, version):
    """Matchs avec forces et chances d'avant-match, et état des forces du jour (prevision.charger)."""
    return prevision.charger(code)


def niveau_avant(saison, club):
    """Niveaux d'avant-match du club, match par match, dans l'ordre des dates."""
    siens = saison[(saison["HomeTeam"] == club) | (saison["AwayTeam"] == club)].sort_values("Date")
    return np.where(siens["HomeTeam"] == club, siens["niveau_dom"], siens["niveau_ext"])


def difficulte_calendrier(etat, restants, niveaux_du_jour):
    """Niveau moyen des adversaires restants de chaque club, terrain compris.

    Un adversaire chez qui l'on se déplace compte pour son niveau plus la moitié de l'avantage
    du terrain (en buts), un adversaire que l'on reçoit pour son niveau moins cette moitié.
    """
    demi = prevision.avantage_terrain(etat) / 2
    lignes = pd.concat([
        pd.DataFrame({"club": restants["HomeTeam"].to_numpy(),
                      "adversaire": restants["AwayTeam"].map(niveaux_du_jour).to_numpy() - demi}),
        pd.DataFrame({"club": restants["AwayTeam"].to_numpy(),
                      "adversaire": restants["HomeTeam"].map(niveaux_du_jour).to_numpy() + demi}),
    ])
    return lignes.groupby("club")["adversaire"].mean()


@st.cache_data
def forces_du_jour(code, version):
    """Chaque club : buts pour et contre, niveau, incertitude, variation sur 5 matchs, rang, calendrier."""
    matchs, etat = donnees(code, version)
    saison = matchs[matchs["Saison"] == SAISON_EN_COURS]
    table = classement(saison)
    forces = prevision.forces(etat, list(table.index))
    forces["variation"] = [forces.loc[club, "niveau"] - niveau_avant(saison, club)[-5:][0] for club in forces.index]
    forces["rang"] = range(1, len(table) + 1)
    forces["joues"] = table["joues"]
    forces["calendrier"] = difficulte_calendrier(etat, matchs_restants(saison), forces["niveau"])
    return forces.sort_values("niveau", ascending=False)


@st.cache_data
def forme_recente(code, version, club, nb=5):
    """Les derniers résultats du club cette saison, du plus ancien au plus récent (V, N, D)."""
    matchs, _ = donnees(code, version)
    saison = matchs[matchs["Saison"] == SAISON_EN_COURS]
    siens = saison[(saison["HomeTeam"] == club) | (saison["AwayTeam"] == club)].sort_values("Date")
    lettres = []
    for m in siens.tail(nb).itertuples():
        if m.FTR == "D":
            lettres.append("N")
        else:
            gagne = (m.FTR == "H") == (m.HomeTeam == club)
            lettres.append("V" if gagne else "D")
    return lettres


@st.cache_data
def fin_de_saison(code, version, nb, graine, incertitude=True, premiers=()):
    """premiers : affiches annoncées pour la prochaine journée, placées en tête du calendrier estimé."""
    matchs, etat = donnees(code, version)
    saison = matchs[matchs["Saison"] == SAISON_EN_COURS]
    table = classement(saison)
    restants = prevision.dater_restants(etat, matchs_restants(saison), calendrier_saison.charger(code, saison),
                                        graine, set(premiers))
    points, rangs = prevision.simuler(etat, table, restants, nb, graine, incertitude)
    synthese = resume(table, points, rangs, CHAMPIONNATS[code])
    bas, haut = np.percentile(points, [10, 90], axis=0)
    fourchette = pd.DataFrame({"bas": bas, "haut_points": haut}, index=table.index)
    # Pronostic d'avant-match de chaque match déjà joué : forces de la veille du match
    fourchette["prevus"] = points_attendus(saison, saison[RESULTATS])
    # Arrondi au dixième, + 0.0 pour éviter d'afficher « -0.0 »
    fourchette["ecart"] = (table["points"] - fourchette["prevus"]).round(1) + 0.0
    fourchette["calendrier"] = difficulte_calendrier(etat, restants, prevision.forces(etat, table.index)["niveau"])
    return synthese.join(fourchette), rangs, list(table.index), len(restants)


@st.cache_data
def joueurs_projetes(code, version, version_joueurs):
    """Meilleurs buteurs et passeurs du championnat, leur projection, et les clubs ESPN non reconnus."""
    matchs, etat = donnees(code, version)
    saison = matchs[matchs["Saison"] == SAISON_EN_COURS]
    tous = stats_joueurs.charger()
    restants = matchs_restants(saison)
    restants["lam"], restants["mu"] = prevision.buts_attendus(etat, restants["HomeTeam"], restants["AwayTeam"])
    calendrier = stats_joueurs.facteur_calendrier(saison, restants)
    inconnus = stats_joueurs.clubs_non_reconnus(tous, set(saison["HomeTeam"]) | set(saison["AwayTeam"]), code)
    return stats_joueurs.projeter(tous, saison, code, calendrier=calendrier), inconnus


def donnees_joueurs():
    """Date du fichier des joueurs, après l'avoir mis à jour s'il a plus de 12 h (None si absent).

    Comme pour les résultats, la mise à jour automatique n'a lieu qu'une fois par session ;
    les tests la désactivent en fixant st.session_state.maj_joueurs à False.
    """
    if st.session_state.get("maj_joueurs", True):
        st.session_state.maj_joueurs = False
        if stats_joueurs.heures_depuis_telechargement() > SEUIL_HEURES:
            try:
                stats_joueurs.telecharger()
            except Exception:  # pas de réseau, ESPN indisponible : on garde le fichier local s'il existe
                pass
    return stats_joueurs.FICHIER_JOUEURS.stat().st_mtime if stats_joueurs.FICHIER_JOUEURS.exists() else None


@st.cache_data
def prochaine_journee(code, version, version_prochains):
    """Matchs annoncés et chances du modèle avec les forces du jour ; nombre de matchs écartés."""
    matchs, etat = donnees(code, version)
    prochains = charger_prochains_matchs(code, matchs[matchs["Saison"] == SAISON_EN_COURS])
    connus = prochains["HomeTeam"].isin(etat.clubs) & prochains["AwayTeam"].isin(etat.clubs)
    prochains = prochains[connus].reset_index(drop=True)
    chances = prevision.probabilites(etat, prochains["HomeTeam"], prochains["AwayTeam"], prochains["Date"])
    return prochains, chances, int((~connus).sum())


@st.cache_data
def chances_matchs(code, version, dom, ext, dates=None):
    """Chances A, D, H d'une liste d'affiches (tuples), à leurs dates si on les donne."""
    _, etat = donnees(code, version)
    return prevision.probabilites(etat, list(dom), list(ext), None if dates is None else list(dates))


@st.cache_data
def grille_scores(code, version, dom, ext):
    _, etat = donnees(code, version)
    return prevision.grille_scores(etat, dom, ext)


@st.cache_data
def bilan_pronostics(code, version, version_pronostics):
    """Bilan des pronostics enregistrés avant les matchs : (ce championnat, les six réunis)."""
    joues = suivi_pronostics.avec_resultats()
    return suivi_pronostics.bilan(joues, code), suivi_pronostics.bilan(joues)


@st.cache_data
def fiabilite(code, version):
    """Chances annoncées avant chaque match de la saison test, et scores face à la référence."""
    test, proba = prevision.predictions_saison_test(code, SAISON_TEST)
    matchs, _ = donnees(code, version)
    reference = proba_frequences(selection(matchs, SAISONS_ENTRAINEMENT), test)
    proba.index = reference.index = test.index
    scores = {nom: (pertes_log(p, test["FTR"]).mean(), pertes_brier(p, test["FTR"]).mean())
              for nom, p in [("modele", proba), ("frequences", reference)]}
    return scores, proba, test


def actualiser():
    """Retélécharge la saison en cours ; renvoie un message pour l'utilisateur."""
    try:
        nouveaux = mettre_a_jour()
    except Exception as erreur:  # pas de réseau, site indisponible…
        return "erreur", f"Mise à jour impossible ({erreur.__class__.__name__}) : les données locales sont utilisées."
    if not nouveaux:
        return "ok", "Données vérifiées : aucun nouveau match depuis la dernière mise à jour."
    return "ok", f"Données mises à jour : {nouveaux} nouveaux matchs."
