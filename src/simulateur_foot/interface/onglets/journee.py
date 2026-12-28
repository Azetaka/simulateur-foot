"""Onglet « Prochaine journée » : chances de chaque match annoncé, puis le détail d'un match."""

import html

import numpy as np
import streamlit as st

from simulateur_foot.interface.commun import (
    NOMS_ISSUES,
    buts,
    date_courte,
    ecusson,
    forces_du_jour,
    forme_html,
    forme_recente,
    grille_scores,
    pied,
    pourcent,
    rang,
)
from simulateur_foot.logos import chemin_club
from simulateur_foot.scores import tirer_scores

SEUIL_ETIQUETTE = 0.14  # en dessous, la part de la barre est trop étroite pour y écrire le pourcentage


def barre_issues(c, chances):
    return "".join(
        f'<div style="width:{chances[r] * 100:.2f}%;background:{c[r]};color:{"#fff" if r == "H" else "#0F1F14"}"'
        f' title="{NOMS_ISSUES[r]} : {pourcent(chances[r])}">'
        f'{pourcent(chances[r]) if chances[r] >= SEUIL_ETIQUETTE else ""}</div>'
        for r in ["H", "D", "A"])


def favori(m, chances):
    issue = chances.idxmax()
    nom = {"H": m["HomeTeam"], "D": "match nul", "A": m["AwayTeam"]}[issue]
    return f"{html.escape(nom)} ({pourcent(chances[issue])})"


def carte_club(ctx, club, role):
    forces = forces_du_jour(ctx.code, ctx.version)
    return f'''<div class="carte-club">{ecusson(chemin_club(ctx.code, club), alt="")}
      <div><div class="role">{role}</div><div class="nom">{html.escape(club)}</div>
      <div class="infos">{rang(ctx.rangs_actuels[club])} · {int(ctx.table_actuelle.loc[club, "points"])} pts ·
        niveau {buts(forces.loc[club, "niveau"])}</div>
      {forme_html(forme_recente(ctx.code, ctx.version, club))}</div></div>'''


def afficher(ctx):
    """Affiche l'onglet ; ctx porte le championnat choisi et ses données (voir app.py)."""
    c, prochains, chances_modele = ctx.c, ctx.prochains, ctx.chances_modele
    if prochains.empty:
        st.html('<div class="accroche"><h2>Prochaine journée</h2><p>Aucun match annoncé pour l\'instant : le '
                'calendrier arrivera avec la prochaine mise à jour des données.</p></div>')
        pied()
        return

    numero = int(ctx.table_actuelle["joues"].median()) + 1
    debut, fin = prochains["Date"].min(), prochains["Date"].max()
    quand = f"le {debut:%d/%m}" if debut == fin else f"du {debut:%d/%m} au {fin:%d/%m}"
    st.html(f'''<div class="accroche"><h2>{rang(numero).replace("ᵉʳ", "ʳᵉ")} journée, {quand}</h2>
      <p>Les chances de chaque issue pour les {len(prochains)} matchs. Choisissez un match pour voir les scores
      les plus probables.</p></div>''')

    affiches = [f"{m.HomeTeam} – {m.AwayTeam}" for m in prochains.itertuples()]
    cle = f"match_journee_{ctx.code}"
    choisi = st.session_state.get(cle)
    i_choisi = affiches.index(choisi) if choisi in affiches else 0

    st.html(f'''<div class="legende">
      <span><i style="background:{c["H"]}"></i>Victoire du club qui reçoit</span>
      <span><i style="background:{c["D"]}"></i>Match nul</span>
      <span><i style="background:{c["A"]}"></i>Victoire du club qui se déplace</span></div>''')
    cartes = []
    for i, m in prochains.iterrows():
        cartes.append(f'''<div class="carte carte-match{" choisi" if i == i_choisi else ""}">
          <div class="haut"><span class="affiche">{html.escape(m["HomeTeam"])} – {html.escape(m["AwayTeam"])}</span>
          <span class="quand">{date_courte(m["Date"], m.get("Heure"))}</span></div>
          <div class="issues">{barre_issues(c, chances_modele.loc[i])}</div>
          <div class="favori">Favori : <b>{favori(m, chances_modele.loc[i])}</b></div></div>''')
    st.html(f'<div class="cartes-matchs">{"".join(cartes)}</div>')
    if ctx.inconnus:
        st.caption(f"{ctx.inconnus} match(s) écarté(s) : club absent des résultats de la saison.")

    choix = st.pills("Choisir un match", affiches, default=affiches[i_choisi], key=cle) or affiches[i_choisi]
    i = affiches.index(choix)
    m, p = prochains.loc[i], chances_modele.loc[i]
    dom, ext = m["HomeTeam"], m["AwayTeam"]
    grille = grille_scores(ctx.code, ctx.version, dom, ext)
    meilleurs = np.argsort(grille.ravel())[::-1][:4]
    scores = "".join(
        f'<span class="{"premier" if k == 0 else ""}"><b>{x // grille.shape[1]} – {x % grille.shape[1]}</b>'
        f'{pourcent(grille.ravel()[x])}</span>' for k, x in enumerate(meilleurs))
    centaines = [round(p[r] * 100) for r in ["H", "D", "A"]]
    st.html(f'''<div class="detail-match">
      <div class="entete-bloc"><h3>{html.escape(dom)} – {html.escape(ext)}</h3>
        <span class="etiquette">{date_courte(m["Date"], m.get("Heure"))}</span></div>
      <p class="phrase">Sur 100 matchs comme celui-ci, <b>{html.escape(dom)}</b> gagne {centaines[0]} fois, il y a
        {centaines[1]} nuls, et <b>{html.escape(ext)}</b> gagne {centaines[2]} fois.</p>
      <div class="deux-clubs">{carte_club(ctx, dom, "Reçoit")}{carte_club(ctx, ext, "Se déplace")}</div>
      <div><div class="petit-titre">Les scores les plus probables</div><div class="scores">{scores}</div></div>
    </div>''')

    cle_tirage = f"tirage_{ctx.code}_{choix}"
    bouton, resultat = st.columns([1, 4], vertical_alignment="center")
    if bouton.button("Jouer le match", type="primary", key=f"jouer_{ctx.code}"):
        (b_dom,), (b_ext,) = tirer_scores(grille, np.random.default_rng())
        st.session_state[cle_tirage] = (int(b_dom), int(b_ext))
    if st.session_state.get(cle_tirage):
        b_dom, b_ext = st.session_state[cle_tirage]
        issue = (f"victoire de {dom}" if b_dom > b_ext else f"victoire de {ext}" if b_ext > b_dom
                 else "match nul")
        resultat.html(f'<div class="tirage" aria-live="polite">Tiré au sort : <b>{b_dom} – {b_ext}</b>, {html.escape(issue)}. '
                      'Relancez pour voir le hasard à l\'œuvre.</div>')
    st.html('<p class="note">Le simulateur ne connaît ni les blessures ni les compositions d\'équipe : il se '
            'fonde sur les résultats. Un favori à 60 % perd ou fait nul 4 fois sur 10.</p>')

    with st.expander("Voir les chiffres"):
        st.dataframe(
            prochains[["Date", "Heure", "HomeTeam", "AwayTeam"]].assign(
                **{f"modele_{r}": chances_modele[r] * 100 for r in "HDA"}),
            hide_index=True, width="stretch",
            column_config={
                "Date": st.column_config.DateColumn(format="DD/MM/YYYY"),
                "HomeTeam": "Domicile", "AwayTeam": "Extérieur",
                **{f"modele_{r}": st.column_config.NumberColumn(titre, format="%.0f %%")
                   for r, titre in [("H", "Victoire domicile"), ("D", "Nul"), ("A", "Victoire extérieur")]},
            })
    pied("Résultats et calendrier : football-data.co.uk")
