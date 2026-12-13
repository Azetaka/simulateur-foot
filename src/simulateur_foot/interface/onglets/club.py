"""Onglet « Mon club » : tout ce que le simulateur sait d'un club."""

import html

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from simulateur_foot import calendrier_saison
from simulateur_foot.interface.commun import (
    FORME,
    buts,
    chance,
    chances_matchs,
    donnees_joueurs,
    ecusson,
    fin_de_saison,
    forces_du_jour,
    forme_html,
    forme_recente,
    joueurs_projetes,
    pied,
    pourcent,
    rang,
)
from simulateur_foot.interface.onglets.saison import NB_SIMULATIONS, libelle_haut
from simulateur_foot.logos import chemin_club


def zones(regles):
    """Les trois enjeux d'une fin de saison : (colonne, libellé de tuile, verbe pour la phrase)."""
    monte = regles.haut[0] != "Ligue des champions"
    return [("titre", "Champion", "est champion"),
            ("haut", libelle_haut(regles),
             "monte directement" if monte else f"finit dans le top {regles.haut[1]}"),
            ("relegation", "Descente", "descend")]


def enjeu(bilan, regles):
    """L'enjeu le plus ouvert du club : celui dont la probabilité est la plus proche de 50 %."""
    ouverture = {colonne: bilan[colonne] * (1 - bilan[colonne]) for colonne, _, _ in zones(regles)}
    colonne = max(ouverture, key=ouverture.get)
    return colonne if ouverture[colonne] >= 0.005 else None


def places(rangs_club, actuel, regles, nb):
    """La fourchette de classement en cases : 8 saisons sur 10 entre `bas` et `haut`."""
    bas, haut = (int(x) for x in np.percentile(rangs_club, [10, 90], method="nearest"))
    plus_probable = int(np.bincount(rangs_club.astype(int)).argmax())
    cases = []
    for place in range(1, nb + 1):
        classes = ["case"]
        if bas <= place <= haut:
            classes.append("dans")
            classes += ["debut"] if place == bas else []
            classes += ["fin"] if place == haut else []
        elif place <= regles.haut[1]:
            classes.append("haut")
        elif place > nb - regles.relegues:
            classes.append("bas")
        if place == actuel:
            classes.append("ici")
        cases.append(f'<div><div class="repere">{"Auj." if place == actuel else ""}</div>'
                     f'<div class="{" ".join(classes)}">{place}</div></div>')
    return bas, haut, plus_probable, "".join(cases)


def afficher(ctx):
    """Affiche l'onglet ; ctx porte le championnat choisi et ses données (voir app.py)."""
    code, version, regles, saison, table = ctx.code, ctx.version, ctx.regles, ctx.saison, ctx.table_actuelle
    clubs = list(table.index)
    choix, _ = st.columns([1, 2])
    club = choix.selectbox("Choisir un club", clubs, key=f"club_fiche_{code}")
    synthese, rangs, ordre, _ = fin_de_saison(code, version, NB_SIMULATIONS, 0, True, ctx.affiches_annoncees)
    bilan = synthese.loc[club]
    forces = forces_du_jour(code, version)
    f = forces.loc[club]
    rang_actuel = ctx.rangs_actuels[club]

    st.html(f'''<div class="carte fiche">{ecusson(chemin_club(code, club), alt="")}
      <div class="milieu"><h2>{html.escape(club)}</h2>
        <div class="infos"><b>{rang(rang_actuel)}</b> · {int(bilan["points"])} points en {int(bilan["joues"])} matchs ·
        différence de buts {int(bilan["diff_buts"]):+d}</div></div>
      <div class="cote"><span class="etiquette">Forme récente</span>
        {forme_html(forme_recente(code, version, club), grand=True)}</div></div>''')

    # La phrase d'ouverture parle de l'enjeu le plus ouvert du club
    principal = enjeu(bilan, regles)
    niveau_rang = list(forces.index).index(club) + 1
    if principal:
        verbe = {colonne: v for colonne, _, v in zones(regles)}[principal]
        phrase = (f"{html.escape(club)} {verbe} dans <b>{pourcent(bilan[principal])}</b> des saisons simulées, "
                  f"avec <b>{bilan['points_finaux']:.0f} points</b> en moyenne.")
    else:
        phrase = (f"{html.escape(club)} finit avec <b>{bilan['points_finaux']:.0f} points</b> en moyenne : ni le "
                  "titre, ni le haut du tableau, ni la descente ne se jouent pour lui.")
    derriere = (f"derrière {html.escape(forces.index[0])}" if niveau_rang == 2 else
                f"le meilleur de {regles.nom}" if niveau_rang == 1 else f"sur {len(forces)} clubs")
    phrase += (f" Son niveau du moment ({buts(f['niveau'])} but contre un club moyen) est le "
               f"{rang(niveau_rang)}, {derriere}." if niveau_rang > 1 else
               f" Son niveau du moment ({buts(f['niveau'])} but contre un club moyen) est {derriere}.")
    st.html(f'<div class="accroche"><p>{phrase}</p></div>')

    tuiles = [f'''<div class="carte tuile"><div class="etiquette">Points en fin de saison</div>
      <div class="valeur">{bilan["points_finaux"]:.0f}</div>
      <div class="detail">entre {bilan["bas"]:.0f} et {bilan["haut_points"]:.0f}, 8 fois sur 10</div></div>''']
    for colonne, libelle, _ in zones(regles):
        detail = ""
        if colonne == "relegation" and regles.barrage and bilan["barrage"] >= 0.005:
            detail = f'<div class="detail">barrage : {chance(bilan["barrage"])}</div>'
        tuiles.append(f'''<div class="carte tuile{" forte" if colonne == principal else ""}">
          <div class="etiquette">{libelle}</div><div class="valeur">{chance(bilan[colonne])}</div>{detail}</div>''')
    st.html(f'<div class="tuiles">{"".join(tuiles)}</div>')

    rangs_club = rangs[:, ordre.index(club)]
    bas, haut, plus_probable, cases = places(rangs_club, rang_actuel, regles, len(clubs))
    fourchette = (f"finit <b>{rang(bas)}</b>" if bas == haut else
                  f"finit <b>entre la {rang(bas)} et la {rang(haut)} place</b>")
    st.html(f'''<div class="carte bloc"><h3 class="titre-carte">Sa fourchette de classement</h3>
      <p class="phrase" style="margin:0;font-size:1.1rem">8 fois sur 10, {html.escape(club)} {fourchette}.
      Place la plus probable : {rang(plus_probable)}.</p>
      <div class="places" style="grid-template-columns:repeat({len(clubs)},minmax(0,1fr))">{cases}</div>
      <div class="legende-places">
        <span><i style="background:{ctx.c["accent"]}"></i>Fourchette probable</span>
        <span><i style="background:{ctx.c["zone_haut"]}"></i>{libelle_haut(regles)}</span>
        <span><i style="background:{ctx.c["zone_bas"]}"></i>Descente</span>
        <span>« Auj. » : sa place aujourd'hui</span></div></div>''')

    # Prochains et derniers matchs
    a_venir = calendrier_saison.prochains_matchs_club(calendrier_saison.charger(code, saison), club)
    lignes_a_venir = []
    if not a_venir.empty:
        chances = chances_matchs(code, version, tuple(a_venir["HomeTeam"]), tuple(a_venir["AwayTeam"]),
                                 tuple(a_venir["Date"]))
        chances.index = a_venir.index
        for i, m in a_venir.iterrows():
            a_domicile = m["HomeTeam"] == club
            adversaire = m["AwayTeam"] if a_domicile else m["HomeTeam"]
            victoire = chances.loc[i, "H" if a_domicile else "A"]
            defaite = chances.loc[i, "A" if a_domicile else "H"]
            lignes_a_venir.append(
                f'''<div class="match-club"><span class="date">{m["Date"]:%d/%m}</span>
                {ecusson(chemin_club(code, adversaire), alt="") or "<span></span>"}
                <span>{html.escape(adversaire)} <span class="lieu">· {"domicile" if a_domicile else "extérieur"}</span></span>
                <span class="chance" title="Victoire {pourcent(victoire)} · nul {pourcent(chances.loc[i, "D"])} ·
                  défaite {pourcent(defaite)}"><i><i style="width:{victoire * 100:.0f}%"></i></i>
                  <b>{pourcent(victoire)}</b></span></div>''')
    siens = saison[(saison["HomeTeam"] == club) | (saison["AwayTeam"] == club)].sort_values("Date")
    lignes_jouees = []
    for m in siens.tail(5).iloc[::-1].itertuples():
        a_domicile = m.HomeTeam == club
        adversaire = m.AwayTeam if a_domicile else m.HomeTeam
        pour, contre = (m.FTHG, m.FTAG) if a_domicile else (m.FTAG, m.FTHG)
        lettre = "N" if pour == contre else "V" if pour > contre else "D"
        lignes_jouees.append(
            f'''<div class="match-club"><span class="date">{m.Date:%d/%m}</span>
            <span class="forme"><i class="{lettre}" title="{FORME[lettre]}">{lettre}</i></span>
            <span>{html.escape(adversaire)} <span class="lieu">· {"domicile" if a_domicile else "extérieur"}</span></span>
            <b>{int(pour)} – {int(contre)}</b></div>''')
    prochains_html = ("".join(lignes_a_venir) if lignes_a_venir else
                      '<p class="note">Calendrier à venir inconnu pour l\'instant.</p>')
    st.html(f'''<div class="deux-colonnes">
      <div class="carte bloc"><h3 class="titre-carte" style="margin:0">Ses prochains matchs</h3>
        <div class="note" style="margin:0 0 .5rem">À droite : ses chances de victoire (survolez pour le nul et la
        défaite).</div>{prochains_html}</div>
      <div class="carte bloc"><h3 class="titre-carte">Ses derniers matchs</h3>{"".join(lignes_jouees)}</div>
    </div>''')

    # Ses meilleurs buteurs
    version_joueurs = donnees_joueurs()
    siens_joueurs = pd.DataFrame()
    if version_joueurs is not None:
        tous, _ = joueurs_projetes(code, version, version_joueurs)
        siens_joueurs = tous[(tous["club"] == club) & (tous["buts"] > 0)]
    if siens_joueurs.empty:
        contenu = ('<p class="note">Aucun joueur de ce club parmi les 50 meilleurs buteurs ou passeurs du '
                   'championnat.</p>')
    else:
        contenu = "".join(
            f'''<div class="rangee"><span class="qui"><b>{html.escape(j.joueur)}</b></span>
              <span class="combien">{int(j.buts)} buts · {int(j.passes)} passe{"s" if j.passes > 1 else ""}</span>
              <span class="projection" style="flex:1 1 16rem">En fin de saison : environ <b>{round(j.buts_prevus)}
              buts</b> (entre {round(j.buts_bas)} et {round(j.buts_haut)})</span></div>'''
            for j in siens_joueurs.sort_values(["buts", "buts_prevus"], ascending=False).head(3)
            .itertuples(index=False))
    st.html(f'<div class="carte bloc"><h3 class="titre-carte">Ses meilleurs buteurs</h3>{contenu}</div>')

    with st.expander("Son niveau depuis 2021"):
        matchs = ctx.matchs
        parcours = pd.concat([
            matchs[matchs["HomeTeam"] == club].assign(niveau=lambda d: d["niveau_dom"]),
            matchs[matchs["AwayTeam"] == club].assign(niveau=lambda d: d["niveau_ext"]),
        ]).sort_values("Date")
        parcours["score"] = (parcours["HomeTeam"] + " " + parcours["FTHG"].astype(int).astype(str) + "–"
                             + parcours["FTAG"].astype(int).astype(str) + " " + parcours["AwayTeam"])
        courbe = alt.Chart(parcours).mark_line(interpolate="step-after", color=ctx.c["accent"],
                                               strokeWidth=2).encode(
            x=alt.X("Date:T", title=None, axis=alt.Axis(format="%Y", tickCount="year")),
            y=alt.Y("niveau:Q", title="Niveau (buts)"),
            tooltip=[alt.Tooltip("Date:T", format="%d/%m/%Y"), alt.Tooltip("score:N", title="Match"),
                     alt.Tooltip("niveau:Q", format="+.2f", title="Niveau avant le match")])
        repere = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(strokeDash=[4, 4], color=ctx.c["D"]).encode(y="y:Q")
        st.altair_chart((repere + courbe).properties(height=260), width="stretch")
        st.caption("Niveau avant chaque match : buts marqués moins buts encaissés par match contre un club "
                   "moyen, sur terrain neutre. 0 = club moyen.")
    pied()
