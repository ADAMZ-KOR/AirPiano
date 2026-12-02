# Air Piano

Piano virtuel à sept touches (Do à Si) contrôlé par la main devant la webcam :
l'index choisit la touche, un pincement pouce-index joue la note.

Projet du cours « Traitement numérique de l'image », ESAIP Ing4 S7, 2026.
Auteur : Adem Bennour.

Chaîne de traitement : image webcam 1280 × 720 → réduction à 960 × 540 et miroir
→ 21 points de la main (MediaPipe Hands) → d'un côté le bout de l'index, filtre 1€
et choix de la touche avec hystérésis ; de l'autre la mesure de pincement, un
automate à deux seuils, puis un classifieur facultatif → note synthétisée.

Tout fonctionne sur le Mac seul : webcam intégrée, haut-parleurs, sans Internet
ni matériel externe.

## Installation (macOS, Python 3.12)

    python3.12 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python etapes/etape1_verif_env.py     # vérifie les versions

mediapipe 0.10.21 est la dernière version disponible pour Mac Intel : ne pas la
mettre à jour. Elle impose numpy < 2 et installe elle-même opencv-contrib-python
et sounddevice.

## Lancer l'application

    python air_piano.py                    # décision par seuils
    python air_piano.py --decision mixte   # seuils + accord du classifieur

Touches (fenêtre vidéo au premier plan) : `m` mode libre / apprentissage,
`1`-`3` mélodie, `i` classifieur, `c` calibrer, `r` zone par défaut,
`d` détails, `q` quitter.

Chaque lancement écrit un journal image par image dans `journaux/`
(`--sans-journal` pour l'éviter). Aucune image n'est enregistrée.

## Reproduire les résultats du rapport

Les études repartent des 8 sessions de `donnees/`, sans webcam. Ordre conseillé :

| commande | durée mesurée | produit |
|---|---|---|
| `python segmentation_classique.py` | 3 min 40 s | `resultats/segmentation_classique.txt` et `.csv`, vidéos `resultats/*_segmentation.mp4` |
| `python reduction_bruit.py` | 10 min | `resultats/reduction_bruit.txt` |
| `python entrainement.py` | 20 s | `resultats_entrainement.txt`, `modele_pincement.json` (utilisé par l'application) |
| `python figures_rapport.py` | 45 s | `resultats/figures/fig_etapes.png`, `fig_conditions.png`, `histogramme_cr.csv` |

Durées mesurées le 26/11/2026 sur un MacBook Pro Intel Core i7-8559U (ordre de grandeur : elles varient selon la charge de la machine).

Les graines aléatoires sont fixées : les tableaux de résultats se reproduisent à
l'identique. Seules les durées par image varient d'un lancement à l'autre.

Attention : ces scripts utilisent toutes les sessions listées dans
`donnees/sessions.txt`. Une nouvelle collecte (`collecte.py`) modifie donc les
résultats.

`resultats/figures/fig_interface.png` et `fig_refused.png` ne sont pas produites
par un script : ce sont des captures d'écran de l'application du 25 novembre 2026,
recadrées sur la fenêtre. Les captures d'origine en plein écran ne sont pas dans
le dossier. Ces deux images ne sont donc pas reproductibles par
`figures_rapport.py`.

Les chiffres de temps réel du rapport (images par seconde, délai image → ordre de
jouer) viennent des journaux de jeu du 25 novembre dans `journaux/`, et non d'un
script d'étude : relancer les études ne les reproduit pas.

## Organisation

- Rapport du projet : `rapport_air_piano.pdf` (en anglais, 28 pages)
- Application : `air_piano.py`, `camera.py`, `suivi_main.py`, `lissage.py`,
  `clavier.py`, `pincement.py`, `son.py`, `apprentissage.py`, `affichage.py`,
  `calibration.json`
- Couche décisionnelle : `caracteristiques.py`, `classifieur.py`,
  `modele_pincement.json`, `collecte.py`, `entrainement.py`,
  `resultats_entrainement.txt`
- Études du cours : `segmentation_classique.py` (chaîne YCbCr, seuillage,
  morphologie, soustraction, Prewitt), `reduction_bruit.py` (moyenneur, médian,
  adaptatif, PSNR), `figures_rapport.py`
- `etapes/` : scripts des étapes 1 à 5 du développement, conservés comme trace
- `donnees/` : 8 sessions du 25/11/2026 (CSV des 21 points + vidéo), 4 conditions
  (lamp normal, dark normal, lamp close, lamp far) × pincements / pièges.
  `session_20261125_174538_pieges.mp4` est illisible ; son CSV reste utilisé
  par `entrainement.py`.
- `journaux/` : journaux image par image de l'application
- `resultats/` : sorties des études et figures du rapport

## Limites connues

Un seul utilisateur et une seule soirée d'enregistrement. Ni la précision de
sélection des touches ni le délai geste → son mesuré par une référence externe
n'ont encore été mesurés (voir le rapport).
