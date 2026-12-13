"""Onglet « La saison » : chances de fin de saison (ou forces du moment) et course au meilleur buteur."""

import html

import streamlit as st

from simulateur_foot.interface.commun import (
    buts,
    chance,
    donnees_joueurs,
    ecusson,
    fin_de_saison,
    forces_du_jour,
    forme_html,
    forme_recente,
    joueurs_projetes,
    pied,
    pourcent,
)
from simulateur_foot.logos import chemin_club

NB_SIMULATIONS = 10_000
SEUIL_TENDANCE = 0.1  # variation du niveau sur 5 matchs (en buts) mise en couleur


def libelle_haut(regles):
    """« Top 4 · Ligue des champions » ou « Montée directe »."""
    nom, places = regles.haut
    return f"Top {places} · {nom}" if nom == "Ligue des champions" else nom


def accroche(synthese, regles):
    """Titre et phrase d'ouverture, écrits d'après les chances de chaque club."""
    favori = synthese["titre"].idxmax()
    p_titre = synthese.loc[favori, "titre"]
    if p_titre >= 0.75:
        titre = f"{favori} file vers le titre"
    elif p_titre >= 0.45:
        titre = f"{favori} favori pour le titre"
    else:
        titre = "La course au titre est ouverte"
    phrases = [f"{favori} est champion dans <b>{pourcent(p_titre)}</b> des fins de saison simulées."]
    poursuivants = synthese.drop(favori).sort_values("haut", ascending=False)
    poursuivants = poursuivants[poursuivants["haut"] >= 0.2].head(3).index.tolist()
    if poursuivants:
        noms = poursuivants[0] if len(poursuivants) == 1 else (
            ", ".join(poursuivants[:-1]) + " et " + poursuivants[-1])
        verbe = "vise" if len(poursuivants) == 1 else "se disputent"
        cible = "la montée" if regles.haut[0] != "Ligue des champions" else "les places suivantes"
        phrases.append(f"{noms} {verbe} {cible}.")
    menace = synthese["relegation"].idxmax()
    p_bas = synthese.loc[menace, "relegation"]
    if p_bas >= 0.5:
        phrases.append(f"En bas, {menace} descend dans <b>{round(p_bas * 10):.0f} cas sur 10</b>.")
    elif p_bas >= 0.1:
        phrases.append(f"En bas, rien n'est joué : le plus menacé, {menace}, descend dans "
                       f"<b>{pourcent(p_bas)}</b> des cas.")
    return titre, " ".join(phrases)


def jauge(valeur, bas=False):
    classes = "jauge" + (" bas" if bas else "") + (" fort" if valeur >= 0.5 else "")
    return f'<div class="{classes}"><i style="width:{valeur * 100:.1f}%"></i><span>{chance(valeur)}</span></div>'


def tableau_chances(ctx, synthese):
    regles, code = ctx.regles, ctx.code
    nb = len(ctx.table_actuelle)
    limites = {regles.haut[1] + 1, nb - regles.relegues + 1}  # trait plus marqué au début d'une zone
    lignes = [f'''<div class="ligne tete"><div>#</div><div></div><div>Club</div><div class="droite">Pts</div>
      <div class="col-forme">Forme</div><div class="droite">Champion</div>
      <div class="droite"><span class="long">{libelle_haut(regles)}</span><span class="court">Top {regles.haut[1]}</span></div>
      <div class="droite">Descente</div></div>''']
    for rang, club in enumerate(ctx.table_actuelle.index, start=1):
        s = synthese.loc[club]
        lignes.append(f'''<div class="ligne{" limite" if rang in limites else ""}">
          <div class="rang">{rang}</div>{ecusson(chemin_club(code, club), alt="")}
          <div class="nom">{html.escape(club)}</div><div class="pts">{int(s["points"])}</div>
          <div class="col-forme">{forme_html(forme_recente(code, ctx.version, club))}</div>
          {jauge(s["titre"])}{jauge(s["haut"])}{jauge(s["relegation"], bas=True)}</div>''')
    st.html(f'<div class="carte tableau">{"".join(lignes)}</div>')
    barrage = (f" La {nb - regles.relegues}ᵉ place joue un barrage ({regles.barrage_aide})."
               if regles.barrage else "")
    st.html(f'<p class="note">Chances calculées en rejouant {NB_SIMULATIONS:,} fois les {ctx.nb_restants} matchs '
            f'restants.'.replace(",", " ") +
            f' Descente : les {regles.relegues} dernières places.{barrage} Forme : V victoire, N nul, '
            f'D défaite sur les 5 derniers matchs, du plus ancien au plus récent.</p>')


def tableau_forces(ctx):
    forces = forces_du_jour(ctx.code, ctx.version)
    haut, bas = forces["niveau"].max(), forces["niveau"].min()
    origine = min(bas, 0) - 0.25  # les barres partent un peu sous le plus faible
    lignes = []
    for n, (club, f) in enumerate(forces.iterrows(), start=1):
        largeur = (f["niveau"] - origine) / (haut - origine) * 85
        v = f["variation"]
        classe = "haut" if v >= SEUIL_TENDANCE else "bas" if v <= -SEUIL_TENDANCE else ""
        lignes.append(f'''<div class="force"><div class="rang">{n}</div>{ecusson(chemin_club(ctx.code, club), alt="")}
          <div class="nom">{html.escape(club)}<small>{f["rang"]}ᵉ du classement</small></div>
          <div class="piste"><i style="width:{largeur:.1f}%"></i><b>{buts(f["niveau"])}</b></div>
          <div class="badge {classe}" title="Variation du niveau sur les 5 derniers matchs">{buts(v)}</div></div>''')
    st.html(f'''<div class="carte forces">
      <p class="note" style="margin:0 0 .5rem">Le classement récompense les points déjà pris. La force du moment
      mesure le niveau réel : qui a battu qui, et par quel écart. C'est elle qui sert à calculer toutes les
      chances. Le niveau se lit en buts : +0,8, c'est battre un club moyen de 0,8 but par match, sur terrain
      neutre.</p>{"".join(lignes)}
      <p class="note">À droite : évolution du niveau sur les 5 derniers matchs. 0 correspond à un club moyen.</p></div>''')


def buteurs(ctx):
    version_joueurs = donnees_joueurs()
    if version_joueurs is None:
        return
    tous, inconnus = joueurs_projetes(ctx.code, ctx.version, version_joueurs)
    top = tous.sort_values(["buts", "buts_prevus"], ascending=False)
    top = top[top["buts"] > 0]
    if top.empty:
        return
    lignes = "".join(
        f'''<div class="rangee"><span class="n">{i}</span>
          <span class="qui"><b>{html.escape(j.joueur)}</b> <span>· {html.escape(j.club)}</span></span>
          <span class="combien"><b>{int(j.buts)}</b> buts</span>
          <span class="projection">environ <b>{round(j.buts_prevus)}</b> en fin de saison</span></div>'''
        for i, j in enumerate(top.head(5).itertuples(index=False), start=1))
    st.html(f'''<div class="carte bloc" style="margin-top:1.4rem"><div class="entete-bloc">
      <h3 class="titre-carte">La course au meilleur buteur</h3></div>{lignes}</div>''')
    with st.expander("Voir les 50 buteurs et passeurs"):
        if inconnus:
            st.warning("Clubs non reconnus dans les données ESPN, leurs joueurs manquent : "
                       f"{', '.join(inconnus)}.")
        choix = st.segmented_control("Classement", ["Buteurs", "Passeurs"], default="Buteurs",
                                     key=f"classement_joueurs_{ctx.code}") or "Buteurs"
        stat = "buts" if choix == "Buteurs" else "passes"
        liste = tous.sort_values([stat, f"{stat}_prevus"], ascending=False).head(50)
        st.dataframe(
            liste[["joueur", "club", "matchs", stat, f"{stat}_prevus", f"{stat}_bas", f"{stat}_haut"]],
            hide_index=True, width="stretch",
            column_config={
                "joueur": st.column_config.TextColumn("Joueur", pinned=True), "club": "Club",
                "matchs": st.column_config.NumberColumn("Matchs", format="%d"),
                stat: st.column_config.NumberColumn(stat.capitalize(), format="%d"),
                f"{stat}_prevus": st.column_config.NumberColumn("Fin de saison", format="%.0f"),
                f"{stat}_bas": st.column_config.NumberColumn("Au moins", format="%.0f",
                                                             help="8 saisons simulées sur 10 au-dessus"),
                f"{stat}_haut": st.column_config.NumberColumn("Au plus", format="%.0f",
                                                              help="8 saisons simulées sur 10 en dessous"),
            })
        st.caption("Le total de fin de saison suppose que chaque joueur garde la même part des matchs de son "
                   "club ; son rythme est ramené vers la moyenne (un départ canon se prolonge rarement tel "
                   "quel) et ajusté selon la difficulté des matchs restants de son club. Données : ESPN.")


def afficher(ctx):
    """Affiche l'onglet ; ctx porte le championnat choisi et ses données (voir app.py)."""
    synthese, _, _, nb_restants = fin_de_saison(ctx.code, ctx.version, NB_SIMULATIONS, 0, True,
                                                ctx.affiches_annoncees)
    ctx.nb_restants = nb_restants
    titre, texte = accroche(synthese, ctx.regles)
    st.html(f'<div class="accroche"><h2>{html.escape(titre)}</h2><p>{texte}</p></div>')

    vue = st.segmented_control("Vue", ["Chances de fin de saison", "Forces du moment"],
                               default="Chances de fin de saison", key=f"vue_saison_{ctx.code}",
                               label_visibility="collapsed") or "Chances de fin de saison"
    if vue == "Chances de fin de saison":
        tableau_chances(ctx, synthese)
        with st.expander("Toutes les chances en chiffres"):
            colonnes = ["points", "points_finaux", "bas", "haut_points", "titre", "haut", "barrage",
                        "relegation", "rang_moyen"]
            if not ctx.regles.barrage:
                colonnes.remove("barrage")
            pct = {c: synthese[c] * 100 for c in ["titre", "haut", "barrage", "relegation"] if c in colonnes}
            st.dataframe(
                synthese[colonnes].assign(**pct).reindex(ctx.table_actuelle.index),
                width="stretch",
                column_config={
                    "points": st.column_config.NumberColumn("Pts", format="%d"),
                    "points_finaux": st.column_config.NumberColumn("Pts en fin de saison", format="%.0f",
                                                                   help="Moyenne des saisons simulées"),
                    "bas": st.column_config.NumberColumn("Au moins", format="%.0f",
                                                         help="8 saisons simulées sur 10 au-dessus"),
                    "haut_points": st.column_config.NumberColumn("Au plus", format="%.0f",
                                                                 help="8 saisons simulées sur 10 en dessous"),
                    "titre": st.column_config.NumberColumn("Champion", format="%.1f %%"),
                    "haut": st.column_config.NumberColumn(ctx.regles.haut[0], format="%.1f %%"),
                    "barrage": st.column_config.NumberColumn("Barrage", format="%.1f %%"),
                    "relegation": st.column_config.NumberColumn("Descente", format="%.1f %%"),
                    "rang_moyen": st.column_config.NumberColumn("Place moyenne", format="%.1f"),
                })
    else:
        tableau_forces(ctx)

    buteurs(ctx)
    pied()
