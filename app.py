"""Application Streamlit : segmentation par KMeans et CAH sur 4 jeux de donnees.

Lancer avec :  streamlit run app.py
Les fichiers de donnees doivent etre dans le meme dossier que app.py.
"""
import base64
import io
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

BASE = Path(__file__).parent


# ----------------------------------------------------------------------
# 1. Chargement et nettoyage (memes etapes que dans les notebooks)
# ----------------------------------------------------------------------
def charger_customer():
    return pd.read_csv(BASE / "Customer_dataset.csv")


def charger_wheat():
    return pd.read_csv(BASE / "wheat_seeds_dataset.csv")


def charger_zoo():
    colonnes = ["animal", "hair", "feathers", "eggs", "milk", "airborne", "aquatic",
                "predator", "toothed", "backbone", "breathes", "venomous", "fins",
                "legs", "tail", "domestic", "catsize", "type"]
    df = pd.read_csv(BASE / "zoo.data", header=None, names=colonnes)
    df = df.drop(columns=["type"])
    return df.set_index("animal")


def charger_forest():
    df = pd.read_csv(BASE / "forestfires.csv")
    df = df.drop_duplicates()
    return df.drop(columns=["X", "Y", "month", "day"])


# ----------------------------------------------------------------------
# 2. Noms des classes (deduits du profil moyen, donc stables)
# ----------------------------------------------------------------------
def noms_customer(df, labels):
    valeur = df.groupby(labels)["Customer Value"].mean()
    fidele = valeur.idxmax()
    return {c: ("fidèle" if c == fidele else "non fidèle") for c in valeur.index}


def noms_wheat(df, labels):
    ordre = df.groupby(labels)["area A"].mean().sort_values().index.tolist()
    textes = ["Petites graines, très asymétriques",
              "Graines moyennes, très symétriques",
              "Grandes graines, assez asymétriques",
              "Grosses graines (mesures de taille les plus élevées)"]
    return {c: t for c, t in zip(ordre, textes)}


def noms_zoo(df, labels):
    noms = {}
    for animal, texte in [("bass", "Vertébrés aquatiques sans pattes (poissons...)"),
                          ("clam", "Invertébrés marins (clam, seawasp)"),
                          ("aardvark", "Animaux terrestres avec pattes (groupe large)"),
                          ("slug", "Invertébrés terrestres sans pattes (slug, worm)")]:
        noms[labels[df.index.get_loc(animal)]] = texte
    return noms


def noms_forest(df, labels):
    moyennes = df.groupby(labels).mean()
    exceptionnel = moyennes["area"].idxmax()
    reste = [c for c in moyennes.index if c != exceptionnel]
    frais = moyennes.loc[reste, "DC"].idxmin()
    noms = {exceptionnel: "Feux exceptionnels (très grande surface)", frais: "Conditions fraîches et humides (début de saison)"}
    for c in reste:
        noms.setdefault(c, "Conditions estivales typiques")
    return noms


# ----------------------------------------------------------------------
# 3. Configuration de chaque jeu de donnees (choix faits dans les notebooks)
# ----------------------------------------------------------------------
THEMES = {
    "customer": dict(
        icone="📱", sous_titre="Segmentation des clients d'un opérateur télécom",
        principal="#1565c0", clair="#e3f2fd", degrade=("#e3f2fd", "#bbdefb", "#e8eaf6"),
        motif=["📱", "📞", "👥", "💬"], fond="customer",
        palette=["#1565c0", "#00acc1", "#5e35b1", "#00897b", "#3949ab"]),
    "wheat": dict(
        icone="🌾", sous_titre="Classification des graines de blé selon leur géométrie",
        principal="#b8860b", clair="#fff8e1", degrade=("#fffde7", "#fff3c4", "#ffe9a8"),
        motif=["🌾", "🌱", "🌻"], fond="wheat",
        palette=["#f9a825", "#8d6e63", "#558b2f", "#ef6c00", "#6d4c41"]),
    "zoo": dict(
        icone="🦁", sous_titre="Regroupement des animaux du zoo par caractéristiques",
        principal="#2e7d32", clair="#e8f5e9", degrade=("#e8f5e9", "#c8e6c9", "#dcedc8"),
        motif=["🦁", "🐘", "🦒", "🐟", "🐾", "🦜"], fond="zoo",
        palette=["#2e7d32", "#ef6c00", "#0277bd", "#8d6e63", "#7b1fa2"]),
    "forest": dict(
        icone="🔥", sous_titre="Typologie des feux de forêt selon la météo et la surface brûlée",
        principal="#d84315", clair="#fff3e0", degrade=("#fff3e0", "#ffccbc", "#ffe0b2"),
        motif=["🔥", "🌲", "🌋", "💧"], fond="forest",
        palette=["#b71c1c", "#ef6c00", "#f9a825", "#6d4c41", "#455a64"]),
}

ICONES = {
    "customer": {"fidèle": "😀", "non fidèle": "😕"},
    "wheat": {
        "Petites graines, très asymétriques": "🌱",
        "Graines moyennes, très symétriques": "🌾",
        "Grandes graines, assez asymétriques": "🌾🌾",
        "Grosses graines (mesures de taille les plus élevées)": "🌾🌾🌾",
    },
    "zoo": {
        "Vertébrés aquatiques sans pattes (poissons...)": "🐟",
        "Invertébrés marins (clam, seawasp)": "🐚",
        "Animaux terrestres avec pattes (groupe large)": "🦁",
        "Invertébrés terrestres sans pattes (slug, worm)": "🐛",
    },
    "forest": {
        "Conditions fraîches et humides (début de saison)": "🌧️",
        "Conditions estivales typiques": "🔥",
        "Feux exceptionnels (très grande surface)": "🌋",
    },
}

CONFIG = {
    "Customer Segmentation (télécom)": dict(
        theme="customer",
        charger=charger_customer, fichier="Customer_dataset.csv", normaliser=True,
        k_kmeans=3, k_cah=2, deploye="CAH", noms=noms_customer, unite="client",
        phrase=lambda nom: f"C'est un client {nom}",
        description="3150 clients d'un opérateur télécom, 12 variables. Modèle déployé : CAH (2 classes)."),
    "Wheat Seeds (graines de blé)": dict(
        theme="wheat",
        charger=charger_wheat, fichier="wheat_seeds_dataset.csv", normaliser=False,
        k_kmeans=4, k_cah=4, deploye="KMeans", noms=noms_wheat, unite="graine",
        phrase=lambda nom: f"Cette graine appartient à la classe : {nom}",
        description="199 graines de blé, 7 mesures géométriques. Modèle déployé : KMeans (4 classes), meilleure silhouette."),
    "Zoo (animaux)": dict(
        theme="zoo",
        charger=charger_zoo, fichier="zoo.data", normaliser=True,
        k_kmeans=5, k_cah=4, deploye="CAH", noms=noms_zoo, unite="animal",
        phrase=lambda nom: f"Cet animal appartient à la classe : {nom}",
        description="101 animaux, 15 caractéristiques booléennes et le nombre de pattes. Modèle déployé : CAH (4 classes)."),
    "Forest Fires (feux de forêt)": dict(
        theme="forest",
        charger=charger_forest, fichier="forestfires.csv", normaliser=True,
        k_kmeans=5, k_cah=3, deploye="CAH", noms=noms_forest, unite="feu",
        phrase=lambda nom: f"Ce feu appartient à la classe : {nom}",
        description="513 feux (après suppression des 4 doublons), 9 variables météo et surface brûlée. Modèle déployé : CAH (3 classes)."),
}


# ----------------------------------------------------------------------
# 4. Entrainement (mis en cache : calcule une seule fois par jeu de donnees)
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Entraînement des modèles...")
def construire(nom_dataset):
    cfg = CONFIG[nom_dataset]
    df = cfg["charger"]()
    x = df.values.astype(float)
    if cfg["normaliser"]:
        x = normalize(x)

    kmeans = KMeans(n_clusters=cfg["k_kmeans"], init="random", max_iter=500,
                    n_init=10, random_state=0).fit(x)
    part_kmeans = kmeans.predict(x)
    part_cah = AgglomerativeClustering(n_clusters=cfg["k_cah"], linkage="average").fit_predict(x)

    partition = part_cah if cfg["deploye"] == "CAH" else part_kmeans
    classes = np.unique(partition)
    centroides = np.array([x[partition == c].mean(axis=0) for c in classes])

    pca = PCA(n_components=2)
    comp = pd.DataFrame(pca.fit_transform(x), columns=["PC1", "PC2"])

    return dict(
        df=df, x=x, partition=partition, classes=classes, centroides=centroides,
        noms=cfg["noms"](df, partition), comp=comp,
        variance=float(np.round(sum(pca.explained_variance_ratio_) * 100, 2)),
        sil_kmeans=float(silhouette_score(x, part_kmeans)),
        sil_cah=float(silhouette_score(x, part_cah)),
    )


def predire_classe(modele, cfg, valeurs):
    """Meme logique que dans les notebooks : classe du centroide le plus proche."""
    obs = np.array(valeurs, dtype=float).reshape(1, -1)
    if cfg["normaliser"]:
        obs = normalize(obs)
    distances = cdist(obs, modele["centroides"])
    return modele["classes"][distances.argmin()]


# ----------------------------------------------------------------------
# 5. Design : un theme (couleurs + fond) par jeu de donnees
# ----------------------------------------------------------------------
def fond_motif(emojis):
    """Fond decoratif : une tuile SVG d'emojis tres pales, repetee."""
    positions = [(18, 55), (120, 40), (205, 110), (60, 150), (150, 195), (235, 235), (20, 235)]
    textes = "".join(
        f"<text x='{x}' y='{y}' font-size='34' opacity='0.30' transform='rotate({(-1) ** i * 12} {x} {y})'>"
        f"{emojis[i % len(emojis)]}</text>"
        for i, (x, y) in enumerate(positions))
    svg = f"<svg xmlns='http://www.w3.org/2000/svg' width='280' height='280'>{textes}</svg>"
    return "url(\"data:image/svg+xml," + quote(svg) + "\")"


@st.cache_data(show_spinner=False)
def fond_personnalise(nom):
    """Si images/fond_<nom>.jpg (ou png) existe, il remplace le motif d'emojis.
    L'image est reduite (1600 px max) et convertie en JPEG pour rester legere."""
    from PIL import Image
    for ext in ("jpg", "jpeg", "png"):
        chemin = BASE / "images" / f"fond_{nom}.{ext}"
        if chemin.exists():
            image = Image.open(chemin).convert("RGB")
            image.thumbnail((1600, 1600))
            tampon = io.BytesIO()
            image.save(tampon, format="JPEG", quality=80)
            octets = base64.b64encode(tampon.getvalue()).decode()
            return f"url(data:image/jpeg;base64,{octets})"
    return None


def appliquer_theme(t):
    photo = fond_personnalise(t["fond"])
    if photo:
        fond = (f"background-image: {photo};"
                "background-size: cover; background-position: center; background-attachment: fixed;")
        panneau = "background: rgba(255,255,255,0.78); backdrop-filter: blur(6px);"
    else:
        d = t["degrade"]
        fond = (f"background-image: {fond_motif(t['motif'])}, "
                f"linear-gradient(135deg, {d[0]} 0%, {d[1]} 55%, {d[2]} 100%);"
                "background-attachment: fixed;")
        panneau = "background: rgba(255,255,255,0.84);"
    st.markdown(f"""
    <style>
    .stApp {{ {fond} color-scheme: light; }}
    [data-testid="stHeader"] {{ background: transparent; }}
    .block-container, [data-testid="stMainBlockContainer"] {{
        {panneau} border-radius: 20px; color: #1f2933;
        padding: 2rem 2.5rem 3rem 2.5rem; margin-top: 1rem;
        box-shadow: 0 6px 24px rgba(0,0,0,0.12);
    }}
    [data-testid="stSidebar"] {{ background: {t['clair']}; border-right: 4px solid {t['principal']}; }}
    [data-testid="stMetric"] {{
        background: {t['clair']}; border-left: 6px solid {t['principal']};
        border-radius: 12px; padding: 12px 16px;
    }}
    button[kind="primary"], [data-testid="stBaseButton-primary"] {{
        background: {t['principal']} !important; border-color: {t['principal']} !important; color: #fff !important; }}
    button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {{ filter: brightness(1.12); }}
    [role="tab"][aria-selected="true"], [role="tab"][aria-selected="true"] p {{ color: {t['principal']} !important; }}
    .react-aria-SelectionIndicator, [data-baseweb="tab-highlight"] {{ background-color: {t['principal']} !important; }}
    [data-testid="stCheckbox"] label:has(input:checked) > div:first-of-type,
    label[data-baseweb="checkbox"]:has(input:checked) > span:first-child {{
        background-color: {t['principal']} !important; border-color: {t['principal']} !important; }}
    h2, h3 {{ color: {t['principal']}; }}
    </style>
    """, unsafe_allow_html=True)


def bandeau(t, titre):
    st.markdown(f"""
    <div style="background: linear-gradient(90deg, {t['principal']}, {t['principal']}bb);
                color: white; padding: 22px 30px; border-radius: 16px; margin-bottom: 18px;
                display: flex; align-items: center; gap: 22px;">
        <div style="font-size: 62px; line-height: 1;">{t['icone']}</div>
        <div>
            <div style="font-size: 30px; font-weight: 700;">{titre}</div>
            <div style="font-size: 15px; opacity: 0.9;">{t['sous_titre']}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def carte_resultat(t, texte, classe, icone):
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:22px; padding:18px 26px; margin:12px 0;
                border-radius:16px; border-left:10px solid {t['principal']}; background:{t['clair']};">
        <div style="font-size:70px; line-height:1;">{icone}</div>
        <div>
            <div style="font-size:28px; font-weight:700; color:{t['principal']};">{texte}</div>
            <div style="font-size:14px; opacity:0.7;">classe {classe}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ----------------------------------------------------------------------
# 6. Interface
# ----------------------------------------------------------------------
st.set_page_config(page_title="Segmentation KMeans / CAH", page_icon="🧩", layout="wide")

choix = st.sidebar.selectbox("Jeu de données", list(CONFIG.keys()))
cfg = CONFIG[choix]
theme = THEMES[cfg["theme"]]
appliquer_theme(theme)
st.sidebar.write(cfg["description"])
bandeau(theme, choix)

if not (BASE / cfg["fichier"]).exists():
    st.error(f"Fichier introuvable : {cfg['fichier']}. "
             f"Placez-le dans le même dossier que app.py ({BASE}).")
    st.stop()

modele = construire(choix)
df = modele["df"]
noms = modele["noms"]
etiquettes = pd.Series(modele["partition"]).map(noms)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Observations", len(df))
c2.metric("Silhouette KMeans", f"{modele['sil_kmeans']:.3f}")
c3.metric("Silhouette CAH", f"{modele['sil_cah']:.3f}")
c4.metric("Modèle déployé", cfg["deploye"])

onglet_pred, onglet_profil, onglet_graph = st.tabs(
    ["Prédiction", "Profil des classes", "Visualisation"])

# --- Prediction -------------------------------------------------------
with onglet_pred:
    st.write(f"Saisissez les caractéristiques d'un(e) {cfg['unite']} pour connaître sa classe.")
    exemples = {"Valeurs médianes": df.median().values.astype(float)}
    for i in range(3):
        exemples[f"Observation {i + 1} du jeu de données"] = df.iloc[i].values.astype(float)
    exemple = st.selectbox("Point de départ", list(exemples.keys()))
    depart = exemples[exemple]

    valeurs = []
    colonnes_ui = st.columns(3)
    for i, col in enumerate(df.columns):
        cle = f"{choix}|{exemple}|{col}"
        zone = colonnes_ui[i % 3]
        if set(df[col].unique()) <= {0, 1}:
            valeurs.append(float(zone.checkbox(col, value=bool(depart[i]), key=cle)))
        else:
            valeurs.append(zone.number_input(col, value=float(depart[i]), key=cle))

    if st.button("Affecter à une classe", type="primary"):
        classe = predire_classe(modele, cfg, valeurs)
        icone = ICONES[cfg["theme"]].get(noms[classe], theme["icone"])
        carte_resultat(theme, cfg["phrase"](noms[classe]), classe, icone)

# --- Profil -----------------------------------------------------------
with onglet_profil:
    st.write("Profil moyen de chaque classe (valeurs d'origine).")
    profil = df.groupby(modele["partition"]).mean().round(2)
    profil.index = [f"{c} - {noms[c]}" for c in profil.index]
    profil["Effectif"] = pd.Series(modele["partition"]).value_counts().sort_index().values
    st.dataframe(profil.T)

# --- Visualisation ----------------------------------------------------
with onglet_graph:
    g1, g2 = st.columns(2)
    effectifs = etiquettes.value_counts()
    g1.plotly_chart(px.bar(x=effectifs.index, y=effectifs.values, color=effectifs.index,
                           text_auto=True, labels={"x": "Classe", "y": "Effectif"},
                           color_discrete_sequence=theme["palette"], template="plotly_white"))
    nuage = modele["comp"].copy()
    nuage["Classe"] = etiquettes.values
    g2.plotly_chart(px.scatter(nuage, x="PC1", y="PC2", color="Classe",
                                color_discrete_sequence=theme["palette"], template="plotly_white"))
    st.caption(f"Les deux composantes de l'ACP conservent {modele['variance']} % de la variance.")
    sil = px.bar(x=["KMEANS", "CAH"], y=[modele["sil_kmeans"], modele["sil_cah"]],
                 color=["KMEANS", "CAH"], text_auto=True,
                 labels={"x": "Modèle", "y": "Silhouette"},
                 color_discrete_sequence=theme["palette"][:2], template="plotly_white")
    st.plotly_chart(sil)
