"""Onglet « Comment ça marche » : la méthode, sa fiabilité et ses limites."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from simulateur_foot import pronostics as suivi_pronostics
from simulateur_foot.interface.commun import (
    NOMS_ISSUES,
    bilan_pronostics,
    decimal,
    fiabilite,
    nom_saison,
    pourcent,
)
from simulateur_foot.modele import RESULTATS, SAISON_TEST

URL_DEPOT = "https://github.com/Azetaka/simulateur-foot"


def comparaison(lignes):
    """Barres horizontales : (libellé, part, est-ce le simulateur)."""
    return "".join(
        f'<div class="{"nous" if nous else ""}"><span>{libelle}</span>'
        f'<span class="piste"><i style="width:{part * 100:.1f}%"></i></span><span>{pourcent(part)}</span></div>'
        for libelle, part, nous in lignes)


def afficher(ctx):
    """Affiche l'onglet ; ctx porte le championnat choisi et ses données (voir app.py)."""
    c, code, regles, version = ctx.c, ctx.code, ctx.regles, ctx.version

    st.html('''<div class="accroche"><h2>Comment ça marche</h2>
      <p>Le simulateur ne regarde que les résultats des matchs depuis 2021. Il procède en trois étapes.</p></div>
    <ol class="etapes">
      <li class="carte"><span class="num">1</span><div><b>Une attaque et une défense par club</b>
        <p>Chaque club a une force en attaque et une en défense, mesurées en buts contre un club moyen. Elles
        sont revues après chaque match : un club qui marque beaucoup contre de bonnes défenses voit son attaque
        monter. Le simulateur sait aussi à quel point il connaît un club : un promu ou un club qui change de
        visage est moins sûr.</p></div></li>
      <li class="carte"><span class="num">2</span><div><b>Des chances pour chaque match</b>
        <p>L'attaque de l'un face à la défense de l'autre, plus l'avantage du terrain, donne les buts attendus
        de chaque club, puis les chances de chaque score, et donc de victoire, de nul et de défaite.</p></div></li>
      <li class="carte"><span class="num">3</span><div><b>10 000 fins de saison</b>
        <p>On rejoue au hasard tous les matchs restants, 10 000 fois. Les forces continuent d'évoluer pendant
        ces matchs simulés, comme dans une vraie saison. Si un club est champion dans 8 900 de ces saisons, ses
        chances de titre sont de 89 %.</p></div></li>
    </ol>''')

    scores, proba_test, test = fiabilite(code, version)
    reel = test["FTR"]
    precision = (proba_test.idxmax(axis=1) == reel).mean()
    domicile = (reel == "H").mean()
    st.html(f'''<div class="texte"><h2>Est-ce fiable ?</h2>
      <p>On a testé le simulateur sur la saison {nom_saison(SAISON_TEST)}, sans lui montrer les résultats : réglé
      sur les saisons d'avant, il a prédit chaque match la veille. En pariant à chaque match sur le favori qu'il
      désignait, on aurait eu raison :</p>
      <div class="carte comparaison">{comparaison([("Le simulateur", precision, True),
                                                   ("Toujours le club qui reçoit", domicile, False),
                                                   ("Au hasard", 1 / 3, False)])}
        <p class="note" style="margin:0">Sur les {len(test)} matchs de {regles.nom} de la saison
        {nom_saison(SAISON_TEST)}.</p></div>
      <p>Ce taux peut sembler modeste, mais le football est un sport très imprévisible, où les nuls et les
      surprises sont fréquents. Ce qui compte surtout, c'est que les chances annoncées soient honnêtes : quand le
      simulateur annonce 60 %, l'événement doit se produire environ 6 fois sur 10.</p>
      <p>Pour les fins de saison, on a rejoué les saisons 2023-24 à 2025-26 des six championnats en coupant
      chacune à la 16ᵉ journée : les points prévus tombaient en moyenne à <b>5 points</b> du total réel, et
      <b>8 clubs sur 10</b> finissaient dans la fourchette annoncée, comme promis. Une bonne part de cet écart
      vient du hasard des matchs restants, qu'aucun modèle ne peut supprimer.</p></div>''')

    fichier_suivi = suivi_pronostics.FICHIER_PRONOSTICS
    bilan_ligue, bilan_tous = (bilan_pronostics(code, version, fichier_suivi.stat().st_mtime)
                               if fichier_suivi.exists() else (None, None))
    if bilan_tous is None:
        suivi = ('<p>Chaque semaine, les chances annoncées pour les matchs à venir sont enregistrées avant qu\'ils '
                 'soient joués. Le bilan apparaîtra ici dès que les premiers matchs suivis auront été joués.</p>')
    else:
        tuiles = []
        for titre, bilan in [(regles.nom, bilan_ligue), ("Les six championnats", bilan_tous)]:
            valeur, detail = (("–", "aucun match suivi pour l'instant") if bilan is None else
                              (pourcent(bilan["precision"]), f"de bons pronostics sur {bilan['matchs']} matchs"))
            tuiles.append(f'<div class="carte tuile"><div class="etiquette">{titre}</div>'
                          f'<div class="valeur">{valeur}</div><div class="detail">{detail}</div></div>')
        suivi = (f'<p>Depuis le {bilan_tous["depuis"]:%d/%m/%Y}, chaque pronostic est enregistré avant le match, '
                 f'puis comparé au résultat.</p><div class="tuiles">{"".join(tuiles)}</div>'
                 '<p class="note">Sur quelques dizaines de matchs, ces chiffres bougent beaucoup d\'une semaine à '
                 'l\'autre. Ils deviendront parlants au fil de la saison.</p>')
    st.html(f'''<div class="texte"><h2>Et cette saison ?</h2>{suivi}
      <h2>Ce que le simulateur ne sait pas</h2>
      <ul><li>les blessures, les suspensions et les compositions d'équipe ;</li>
        <li>les transferts, jusqu'à ce qu'ils se voient dans les résultats ;</li>
        <li>la fatigue des matchs de coupe et de coupe d'Europe.</li></ul></div>''')

    with st.expander("Pour les curieux : les chances annoncées sont-elles honnêtes ?"):
        st.markdown("On range les matchs de la saison test selon la chance annoncée, puis on regarde combien de "
                    "fois l'issue s'est vraiment produite. Un modèle parfait aurait tous ses points sur la "
                    "diagonale pointillée ; au-dessus, il sous-estime ; en dessous, il surestime.")
        lignes = []
        for issue in RESULTATS:
            tranches = pd.qcut(proba_test[issue], 5, duplicates="drop")
            groupe = pd.DataFrame({"annonce": proba_test[issue], "arrive": reel == issue}).groupby(
                tranches, observed=True)
            for _, g in groupe:
                lignes.append((NOMS_ISSUES[issue], g["annonce"].mean(), g["arrive"].mean(), len(g)))
        calibration = pd.DataFrame(lignes, columns=["issue", "annonce", "arrive", "matchs"])
        echelle = alt.Scale(domain=[NOMS_ISSUES[r] for r in ["H", "D", "A"]], range=[c[r] for r in ["H", "D", "A"]])
        diagonale = alt.Chart(pd.DataFrame({"x": [0, 0.8]})).mark_line(
            strokeDash=[4, 4], strokeWidth=1, color=c["D"]).encode(x="x:Q", y="x:Q")
        courbes = alt.Chart(calibration).encode(
            x=alt.X("annonce:Q", title="Chance annoncée", axis=alt.Axis(format=".0%"),
                    scale=alt.Scale(domain=[0, 0.8])),
            y=alt.Y("arrive:Q", title="Ce qui est vraiment arrivé", axis=alt.Axis(format=".0%"),
                    scale=alt.Scale(domain=[0, 0.8])),
            color=alt.Color("issue:N", scale=echelle, title=None, legend=alt.Legend(orient="top")),
            order="annonce:Q",
            tooltip=[alt.Tooltip("issue:N", title="Issue"), alt.Tooltip("annonce:Q", format=".0%", title="Annoncé"),
                     alt.Tooltip("arrive:Q", format=".0%", title="Arrivé"), alt.Tooltip("matchs:Q", title="Matchs")])
        st.altair_chart((diagonale + courbes.mark_line(strokeWidth=2) + courbes.mark_circle(size=90, opacity=1))
                        .properties(height=360), width="stretch")

        st.markdown(f"**Les plus grosses surprises de {nom_saison(SAISON_TEST)}** : les résultats que le "
                    "simulateur jugeait les moins probables.")
        chance_reelle = proba_test.to_numpy()[np.arange(len(test)), proba_test.columns.get_indexer(reel)]
        surprises = test.assign(chance=chance_reelle * 100).nsmallest(8, "chance")
        st.dataframe(
            surprises.assign(Score=surprises["FTHG"].astype(int).astype(str) + " – "
                             + surprises["FTAG"].astype(int).astype(str))
            [["Date", "HomeTeam", "Score", "AwayTeam", "chance"]]
            .rename(columns={"HomeTeam": "Domicile", "AwayTeam": "Extérieur"}),
            hide_index=True, width="stretch",
            column_config={"Date": st.column_config.DateColumn(format="DD/MM/YYYY"),
                           "chance": st.column_config.NumberColumn("Chance annoncée", format="%.0f %%")})
        (log_m, brier_m), (log_r, brier_r) = scores["modele"], scores["frequences"]
        st.caption(f"Scores techniques sur la saison test : log-loss {decimal(log_m)} "
                   f"({decimal(log_m - log_r, signe=True)} par rapport aux seules fréquences), score de Brier "
                   f"{decimal(brier_m)} ({decimal(brier_m - brier_r, signe=True)}). Plus bas, c'est mieux.")

    st.html(f'''<div class="pied"><span>Résultats : football-data.co.uk, mis à jour automatiquement · joueurs :
      ESPN.</span><a href="{URL_DEPOT}" target="_blank">Code, calibration et scores détaillés sur GitHub</a></div>''')
