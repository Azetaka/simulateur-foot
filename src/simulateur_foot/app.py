"""Interface du simulateur : choix du championnat, puis quatre rubriques.

Ce fichier pose l'en-tête et prépare les données du championnat choisi ; chaque onglet vit dans
interface/onglets/ et les éléments partagés (styles, composants, calculs en cache) dans interface/commun.py.

Lancement : uv run simulateur-foot interface
"""

from types import SimpleNamespace

import streamlit as st

from simulateur_foot import collecte_resultats
from simulateur_foot.championnats import CHAMPIONNATS, PAR_DEFAUT
from simulateur_foot.interface.commun import (
    CSS,
    THEMES,
    donnees,
    ecusson,
    nom_saison,
    prochaine_journee,
    version_donnees,
)
from simulateur_foot.interface.onglets import club, journee, methode
from simulateur_foot.interface.onglets import saison as saison_onglet
from simulateur_foot.logos import chemin_championnat
from simulateur_foot.prediction import SAISON_EN_COURS
from simulateur_foot.simulation import classement

# ---------- En-tête ----------

st.set_page_config(page_title="Simulateur foot", page_icon="⚽", layout="wide")
mode = "dark" if st.context.theme.type == "dark" else "light"
c = THEMES[mode]
css = CSS
for cle, valeur in c.items():
    if isinstance(valeur, str):
        css = css.replace(f"__{cle}__", valeur)
st.html(css)

codes = list(CHAMPIONNATS)
# L'adresse n'est lue qu'au premier passage. Ensuite, le choix vit dans st.session_state.
# Un `default` relu à chaque passage changerait l'identité du widget et ferait perdre un clic sur deux.
if "championnat" not in st.session_state:
    code_url = st.query_params.get("championnat", PAR_DEFAUT)
    st.session_state.championnat = code_url if code_url in codes else PAR_DEFAUT
elif st.session_state.championnat is None:  # un clic sur le championnat déjà choisi le désélectionne
    st.session_state.championnat = st.session_state.get("dernier_championnat", PAR_DEFAUT)
barre_championnat, barre_donnees = st.columns([5, 5], vertical_alignment="center")
code = barre_championnat.segmented_control(
    "Championnat", codes, key="championnat",
    format_func=lambda x: CHAMPIONNATS[x].nom, label_visibility="collapsed") or PAR_DEFAUT
st.query_params["championnat"] = st.session_state.dernier_championnat = code
regles = CHAMPIONNATS[code]
version = version_donnees()

matchs, etat = donnees(code, version)
saison = matchs[matchs["Saison"] == SAISON_EN_COURS]
table_actuelle = classement(saison)
rangs_actuels = {club: i + 1 for i, club in enumerate(table_actuelle.index)}

journees = int(table_actuelle["joues"].median())
st.html(f"""
<div class="bandeau"><div>
  <div class="sur-titre">Simulateur foot · {regles.pays} · saison {nom_saison(SAISON_EN_COURS)}</div>
  <h1>{regles.nom}</h1>
  <p>Après {journees} journées · résultats au {saison["Date"].max():%d/%m/%Y}</p>
</div>{ecusson(chemin_championnat(code), "ecusson-ligue", regles.nom)}</div>
""")

barre_donnees.caption("Résultats football-data.co.uk, mis à jour automatiquement deux fois par semaine "
                      "sur GitHub. Pour les récupérer en local : git pull.")

fichier_prochains = collecte_resultats.FICHIER_PROCHAINS  # lu sur le module : les tests le remplacent
version_prochains = fichier_prochains.stat().st_mtime if fichier_prochains.exists() else 0
prochains, chances_modele, inconnus = prochaine_journee(code, version, version_prochains)
affiches_annoncees = tuple(sorted(zip(prochains["HomeTeam"], prochains["AwayTeam"])))

onglet_saison, onglet_journee, onglet_club, onglet_methode = st.tabs(
    ["La saison", "Prochaine journée", "Mon club", "Comment ça marche"])


# Ce que les onglets reçoivent : le championnat choisi et ses données
ctx = SimpleNamespace(
    affiches_annoncees=affiches_annoncees, c=c, chances_modele=chances_modele, code=code, inconnus=inconnus, matchs=matchs, etat=etat,
    prochains=prochains, rangs_actuels=rangs_actuels, regles=regles, saison=saison,
    table_actuelle=table_actuelle, version=version)

for onglet, module in [(onglet_saison, saison_onglet), (onglet_journee, journee),
                       (onglet_club, club), (onglet_methode, methode)]:
    with onglet:
        module.afficher(ctx)
