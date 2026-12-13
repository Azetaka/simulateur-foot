"""Onglet « Les forces du moment »."""

import html

import streamlit as st

from simulateur_foot.interface.commun import (
    chiffre_cle,
    decimal,
    ecusson,
    explication,
    forces_du_jour,
    rang,
)
from simulateur_foot.logos import chemin_club

SEUIL_TENDANCE = 0.15  # but de niveau gagné ou perdu sur 5 matchs pour parler de hausse ou de baisse


def buts(valeur, signe=True):
    """Un nombre de buts au dixième, avec son signe : « +0,8 »."""
    return decimal(round(valeur, 1) + 0.0, 1, signe=signe)  # + 0.0 : jamais « -0,0 »


def afficher(ctx):
    """Affiche l'onglet ; ctx porte le championnat choisi et ses données (voir app.py)."""
    code, version = ctx.code, ctx.version

    explication("Les clubs rangés par leur niveau d'aujourd'hui, celui qui sert à tous les calculs : "
                "l'écart de buts moyen qu'ils feraient contre un club moyen, sur terrain neutre. Un niveau "
                "de +0,8, c'est battre un adversaire moyen de 0,8 but par match en moyenne. Le classement "
                "récompense les points déjà pris ; le niveau, lui, juge la force actuelle. Quand les deux "
                "divergent, c'est un club en avance ou en retard sur son niveau réel. La variation à droite "
                "donne la tendance sur les 5 derniers matchs.", titre="Comment lire ce classement")
    forces = forces_du_jour(code, version)
    plus_fort, en_forme, en_peine = forces.index[0], forces["variation"].idxmax(), forces["variation"].idxmin()
    f1, f2, f3 = st.columns(3)
    chiffre_cle(f1, "Le plus fort aujourd'hui", ecusson(chemin_club(code, plus_fort)) + plus_fort,
                f"Niveau {buts(forces.loc[plus_fort, 'niveau'])} · "
                f"{rang(int(forces.loc[plus_fort, 'rang']))} du classement")
    chiffre_cle(f2, "En pleine forme", ecusson(chemin_club(code, en_forme)) + en_forme,
                f"{buts(forces.loc[en_forme, 'variation'])} but de niveau sur ses 5 derniers matchs")
    chiffre_cle(f3, "En difficulté", ecusson(chemin_club(code, en_peine)) + en_peine,
                f"{buts(forces.loc[en_peine, 'variation'])} but de niveau sur ses 5 derniers matchs")

    bas, haut = min(forces["niveau"].min(), 0) - 0.2, forces["niveau"].max() + 0.2
    pct = lambda valeur: f"{(valeur - bas) / (haut - bas) * 100:.2f}"
    lignes = []
    for i, (club, ligne) in enumerate(forces.iterrows(), start=1):
        avance = int(ligne.rang) - i  # positif : mieux placé au niveau qu'au classement
        commentaire = (" · mieux que son classement" if avance >= 2 else
                       " · moins bien que son classement" if avance <= -2 else "")
        classe = "haut" if ligne.variation >= SEUIL_TENDANCE else "bas" if ligne.variation <= -SEUIL_TENDANCE else ""
        logo = ecusson(chemin_club(code, club), alt=club)
        lignes.append(f"""
<div class="jr fr">
  <div class="rang">{i}</div>{logo}
  <div class="ident"><b>{html.escape(club)}</b><span>{rang(int(ligne.rang))} du classement{commentaire}</span></div>
  <div class="piste">
    <div class="repere" style="left:{pct(0)}%" title="0 : club moyen"></div>
    <div class="actuel" style="width:{pct(ligne.niveau)}%"></div>
    <span class="val" style="left:{pct(ligne.niveau)}%">{buts(ligne.niveau)}</span>
  </div>
  <div class="delta {classe}" title="Variation du niveau sur les 5 derniers matchs">{buts(ligne.variation)}</div>
  <div class="bulle">
    <div class="tete">{logo}<div><b>{html.escape(club)}</b><span>{rang(i)} au niveau, {rang(int(ligne.rang))} au classement</span></div></div>
    <dl>
      <dt>Niveau</dt><dd class="fort">{buts(ligne.niveau)} ± {buts(ligne.incertitude, signe=False)}</dd>
      <dt>Buts marqués</dt><dd>{buts(ligne.buts_pour, signe=False)} par match</dd>
      <dt>Buts encaissés</dt><dd>{buts(ligne.buts_contre, signe=False)} par match</dd>
      <dt>5 derniers matchs</dt><dd>{buts(ligne.variation)} de niveau</dd>
      <dt>Matchs joués</dt><dd>{int(ligne.joues)}</dd>
      <dt>Adversaires restants</dt><dd>niveau {buts(ligne.calendrier)} en moyenne</dd>
    </dl>
  </div>
</div>""")
    st.html('<div class="legende-classement"><span><i></i>Niveau aujourd\'hui (buts d\'écart contre un club moyen)</span>'
            '<span><i class="repere-leg"></i>0, un club moyen</span>'
            f'<span>Variation sur 5 matchs : <b>plein</b> en hausse de {buts(SEUIL_TENDANCE, False)} but ou plus, '
            f'<b>pointillé</b> en baisse d\'autant</span></div>'
            f'<div class="classement">{"".join(lignes)}</div>')
    dur, facile = forces["calendrier"].idxmax(), forces["calendrier"].idxmin()
    st.caption(f"Buts marqués et encaissés : par match, contre un club moyen, sur terrain neutre. Le « ± » "
               f"donne l'incertitude du niveau (un écart-type) : elle est plus grande pour un club qui a "
               f"peu joué, comme un promu en début de saison. Survolez un club pour le détail. Calendrier "
               f"restant le plus dur : {dur} (adversaires de niveau {buts(forces.loc[dur, 'calendrier'])} "
               f"en moyenne, terrain compris), le plus abordable : {facile} "
               f"({buts(forces.loc[facile, 'calendrier'])}).")
