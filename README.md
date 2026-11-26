# Segmentation par KMeans et CAH : application Streamlit

Application web qui segmente **quatre jeux de données** avec deux méthodes de clustering, **KMeans** et **CAH** (classification ascendante hiérarchique), puis permet de **prédire la classe d'une nouvelle observation**.

> **Démo en ligne** : *(à compléter avec l'adresse `.streamlit.app` de l'application)*

## Jeux de données

| Jeu de données | Source | Observations | Variables utilisées |
|---|---|---|---|
| Customer Segmentation (clients télécom) | *(à compléter : source du jeu de données du TP)* | 3150 | 12 |
| Wheat Seeds (graines de blé) | UCI, jeu de données *Seeds* (version de 199 lignes utilisée en cours) | 199 | 7 mesures géométriques |
| Zoo (animaux) | [UCI Zoo](https://archive.ics.uci.edu/dataset/111/zoo) | 101 | 15 booléennes + nombre de pattes |
| Forest Fires (feux de forêt) | [UCI Forest Fires](https://archive.ics.uci.edu/dataset/162/forest+fires) | 513 (après nettoyage) | 9 (indices météo, météo, surface brûlée) |

### Nettoyage appliqué

- **Zoo** : fichier sans en-tête (les noms de colonnes viennent de `zoo.names`) ; suppression de la colonne `type` (vraie classe, inutile en clustering) ; le nom de l'animal sert d'index. Aucune valeur manquante ni doublon.
- **Forest Fires** : suppression des **4 lignes dupliquées** (517 → 513) ; suppression de `month` et `day` (texte) et de `X`, `Y` (coordonnées de grille, pas des mesures).
- **Wheat Seeds** et **Customer** : aucune valeur manquante, rien à supprimer.

## Méthodologie

Les étapes sont les mêmes pour chaque jeu de données :

1. **Exploration** : `head`, `shape`, `info`, `describe`.
2. **Nettoyage** (voir ci-dessus).
3. **Normalisation** avec `sklearn.preprocessing.normalize` pour Customer, Zoo et Forest Fires. Attention : cette fonction normalise **chaque ligne** (chaque observation a une norme de 1), pas chaque colonne. Wheat Seeds n'est pas normalisé.
4. **ACP à 2 composantes**, uniquement pour visualiser les classes.
5. **KMeans** : choix du nombre de classes par la méthode du coude (`KElbowVisualizer`).
6. **CAH** : dendrogramme (`linkage='average'`), nombre de classes choisi sur le plus grand saut de hauteur.
7. **Comparaison par le score de silhouette** : le modèle déployé est celui qui a la meilleure silhouette.
8. **Déploiement** : chaque classe est représentée par son **centroïde** (moyenne de ses observations) ; une nouvelle observation est affectée à la classe du centroïde le plus proche (distance euclidienne, après la même normalisation).

## Résultats

| Jeu de données | KMeans (k) | Silhouette KMeans | CAH (k) | Silhouette CAH | Modèle déployé |
|---|---|---|---|---|---|
| Customer | 3 | 0,785 | 2 | 0,885 | CAH |
| Wheat Seeds | 4 | 0,416 | 4 | 0,388 | KMeans |
| Zoo | 5 | 0,418 | 4 | 0,488 | CAH |
| Forest Fires | 5 | 0,399 | 3 | 0,780 | CAH |

Les silhouettes de KMeans proviennent des notebooks ; l'application fixe `random_state=0`, donc ses valeurs peuvent différer légèrement (par exemple 0,434 pour le Zoo).

### Classes obtenues

- **Wheat Seeds** : petites graines très asymétriques ; graines moyennes très symétriques ; grandes graines assez asymétriques ; grosses graines. Les classes se distinguent surtout par la surface, puis par l'asymétrie.
- **Zoo** : vertébrés aquatiques sans pattes (poissons, mais aussi dauphin, phoque…) ; invertébrés marins (`clam`, `seawasp`) ; invertébrés terrestres sans pattes (`slug`, `worm`) ; et un grand groupe d'animaux terrestres avec pattes.
- **Forest Fires** : conditions fraîches et humides (début de saison) ; conditions estivales typiques ; feux exceptionnels (très grande surface, 3 observations).
- **Customer** : clients fidèles et non fidèles.

### Limites à connaître

- Le CAH avec le critère `average` isole facilement de **très petites classes** (2 ou 3 observations) et produit une classe très large (78 animaux sur 101 pour le Zoo). Sa silhouette est meilleure, mais ses classes sont moins parlantes que celles de KMeans : un meilleur score ne veut pas dire des classes plus utiles.
- Le clustering regroupe selon les **variables fournies**, pas selon la biologie : un dauphin est classé avec les poissons.
- Les deux composantes de l'ACP ne conservent qu'une partie de l'information (environ 65 % pour le Zoo, 90 % pour Forest Fires) : le nuage de points est une vue partielle.
- Pour Wheat Seeds, sans normalisation, les classes dépendent surtout de la surface et de l'asymétrie, qui ont les plus grandes échelles.

## L'application

Un menu latéral permet de choisir le jeu de données ; l'interface change de thème (couleurs, fond, icônes) selon le jeu choisi. Trois onglets :

- **Prédiction** : saisir les caractéristiques d'une nouvelle observation (ou partir des valeurs médianes ou d'une observation existante), puis obtenir sa classe avec une icône correspondante.
- **Profil des classes** : moyenne de chaque variable par classe, et effectifs.
- **Visualisation** : effectifs par classe, nuage de points ACP, comparaison des silhouettes KMeans et CAH.

Quatre cartes en haut de page rappellent le nombre d'observations, les deux silhouettes et le modèle déployé.

## Structure du dépôt

```
.
├── app.py                      # application Streamlit
├── requirements.txt            # dépendances
├── .streamlit/config.toml      # thème clair
├── Customer_dataset.csv
├── wheat_seeds_dataset.csv
├── zoo.data
├── forestfires.csv
├── images/                     # (optionnel) fond_customer / fond_wheat / fond_zoo / fond_forest en .jpg ou .png
└── notebooks/                  # notebooks d'analyse (KMeans et CAH pour chaque jeu de données)
```

## Lancer l'application en local

```bash
git clone https://github.com/patricisto1-arch/examen_machine_learning.git
cd examen_machine_learning
pip install -r requirements.txt
streamlit run app.py
```

Les fichiers de données doivent rester dans le même dossier que `app.py`. Sous Linux et sur Streamlit Community Cloud, les noms de fichiers sont sensibles à la casse (`Customer_dataset.csv`).

## Déploiement

L'application est déployée sur **Streamlit Community Cloud** à partir de ce dépôt : fichier principal `app.py`, branche `main`.

## Technologies

Python, pandas, NumPy, scikit-learn (KMeans, AgglomerativeClustering, PCA, silhouette), SciPy, Plotly, Streamlit.

## Auteur

*(à compléter : nom, formation, date de rendu)*
