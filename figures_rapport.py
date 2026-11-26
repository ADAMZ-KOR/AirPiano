"""Air Piano - Étape 9c : figures du rapport, produites à partir des enregistrements.

Ce script fabrique les images et les chiffres illustrés dans le rapport :

1. fig_etapes.png      : les étapes de la chaîne classique sur UNE image
                         (image, Cr, seuillage, morphologie, référence,
                         soustraction, région + contour, points de MediaPipe).
2. fig_conditions.png  : une image par condition (près, normal, loin, sombre)
                         avec la région classique (vert) et le rectangle de
                         MediaPipe (bleu).
3. histogramme_cr.csv  : répartition de Cr dans la paume et dans le fond,
                         pour l'enregistrement « lampe, distance normale ».

Choix des images : pour ne pas choisir « à la main » un exemple flatteur,
chaque image retenue est celle dont le recouvrement (IoU) est le plus proche
de la médiane de son enregistrement. Quand la chaîne classique ne trouve
aucune région, le recouvrement de l'image vaut 0.

Aucune dépendance supplémentaire : OpenCV et NumPy uniquement.

Lancement (environnement virtuel activé) :
    python figures_rapport.py
Résultats dans le dossier « resultats/figures ».
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

import segmentation_classique as sc
from caracteristiques import charger_session
from suivi_main import CONNEXIONS

DOSSIER_FIGURES = sc.DOSSIER_RESULTATS / "figures"

# Ordre et libellés des conditions (notes saisies pendant la collecte).
CONDITIONS = [
    ("lamp, close", "Lamp, close"),
    ("lamp, normal", "Lamp, normal distance"),
    ("lamp, far", "Lamp, far"),
    ("dark, normal", "Dark"),
]
CONDITION_ETAPES = "lamp, normal"       # enregistrement utilisé pour la figure des étapes et l'histogramme

VERT = (60, 200, 60)                    # région classique (BGR)
BLEU = (255, 120, 0)                    # rectangle de MediaPipe (BGR)
POINTS_PAUME = [0, 1, 5, 9, 13, 17]     # points de MediaPipe qui délimitent la paume


# ------------------------------------------------------------ choix des images

def sessions_pincements() -> dict:
    """Associe chaque condition à son enregistrement de pincements lisible."""
    conditions = sc.lire_conditions()
    trouvees = {}
    for chemin in sorted(sc.DOSSIER_DONNEES.glob("session_*_pincements.csv")):
        condition = conditions.get(chemin.name, "")
        if condition and condition not in trouvees and chemin.with_suffix(".mp4").exists():
            trouvees[condition] = chemin
    return trouvees


def recouvrements(chemin_csv: Path):
    """IoU de chaque image où MediaPipe voit la main (0 si aucune région classique)."""
    session = charger_session(chemin_csv)
    reference = sc.reference_peau_statique(chemin_csv.with_suffix(".mp4"))
    video = cv2.VideoCapture(str(chemin_csv.with_suffix(".mp4")))
    ious = {}
    numero = 0
    while True:
        lue, image = video.read()
        if not lue or numero >= len(session["t"]):
            break
        if session["main"][numero]:
            hauteur, largeur = image.shape[:2]
            resultat = sc.segmenter_main(image, reference)["resultat"]
            rect_ia = sc.rectangle_mediapipe(session["points"][numero], largeur, hauteur)
            ious[numero] = sc.recouvrement(resultat[2], rect_ia) if resultat is not None else 0.0
        numero += 1
    video.release()
    return session, reference, ious


def image_mediane(ious: dict) -> int:
    """Numéro de l'image dont l'IoU est le plus proche de la médiane."""
    numeros = np.array(sorted(ious))
    valeurs = np.array([ious[n] for n in numeros])
    return int(numeros[np.argmin(np.abs(valeurs - np.median(valeurs)))])


def lire_image(chemin_csv: Path, numero: int) -> np.ndarray:
    video = cv2.VideoCapture(str(chemin_csv.with_suffix(".mp4")))
    video.set(cv2.CAP_PROP_POS_FRAMES, numero)
    lue, image = video.read()
    video.release()
    if not lue:
        raise RuntimeError(f"Image {numero} illisible dans {chemin_csv.with_suffix('.mp4').name}")
    return image


# ------------------------------------------------------------------- dessin

def en_couleur(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image


def image_comparee(image, session, reference, numero, epaisseur=3, gain=1.0):
    """Image augmentée : région classique et son rectangle (vert), rectangle de MediaPipe (bleu)."""
    hauteur, largeur = image.shape[:2]
    etapes = sc.segmenter_main(image, reference)
    resultat = etapes["resultat"]
    fond = cv2.convertScaleAbs(image, alpha=gain) if gain != 1.0 else image    # éclaircissement pour l'affichage seulement
    if resultat is not None:
        sortie = sc.image_augmentee(fond, resultat[0], sc.contour_prewitt(resultat[0]), "")
        x0, y0, x1, y1 = [int(v) for v in resultat[2]]
        cv2.rectangle(sortie, (x0, y0), (x1, y1), VERT, epaisseur)
    else:
        sortie = fond.copy()
    x0, y0, x1, y1 = [int(v) for v in sc.rectangle_mediapipe(session["points"][numero], largeur, hauteur)]
    cv2.rectangle(sortie, (x0, y0), (x1, y1), BLEU, epaisseur)
    return sortie, etapes


def image_points(image, session, numero):
    """Squelette des 21 points de MediaPipe enregistrés pour cette image."""
    hauteur, largeur = image.shape[:2]
    sortie = image.copy()
    points = (session["points"][numero][:, :2] * [largeur, hauteur]).astype(int)
    for a, b in CONNEXIONS:
        cv2.line(sortie, tuple(int(v) for v in points[a]), tuple(int(v) for v in points[b]), (255, 255, 255), 3, cv2.LINE_AA)
    for point in points:
        cv2.circle(sortie, tuple(int(v) for v in point), 6, (255, 150, 40), -1, cv2.LINE_AA)
    return sortie


def planche(panneaux, colonnes, taille, marge=14, bandeau=40, echelle=0.62):
    """Assemble des panneaux (image, titre) en grille, sur fond blanc, titre au-dessus de chaque panneau."""
    largeur, hauteur = taille
    lignes = (len(panneaux) + colonnes - 1) // colonnes
    sortie = np.full((lignes * (hauteur + bandeau) + marge, colonnes * (largeur + marge) + marge, 3), 255, np.uint8)
    for i, (image, titre) in enumerate(panneaux):
        x = marge + (i % colonnes) * (largeur + marge)
        y = (i // colonnes) * (hauteur + bandeau) + bandeau
        sortie[y:y + hauteur, x:x + largeur] = cv2.resize(en_couleur(image), (largeur, hauteur), interpolation=cv2.INTER_AREA)
        cv2.putText(sortie, titre, (x, y - 12), cv2.FONT_HERSHEY_SIMPLEX, echelle, (30, 30, 30), 1, cv2.LINE_AA)
    return sortie


# ---------------------------------------------------------------- histogramme

def echantillons_cr(chemin_csv: Path, pas: int = 15):
    """Valeurs de Cr dans la paume et dans le fond, une image sur « pas ».

    Paume : enveloppe convexe des points de la paume, légèrement érodée.
    Fond  : un pixel sur 50, hors du rectangle de la main agrandi de 40 pixels.
    """
    session = charger_session(chemin_csv)
    video = cv2.VideoCapture(str(chemin_csv.with_suffix(".mp4")))
    paume, fond = [], []
    numero = 0
    while True:
        lue, image = video.read()
        if not lue:
            break
        if numero % pas == 0 and numero < len(session["t"]) and session["main"][numero]:
            _, _, cr = sc.composantes_ycbcr(image)
            hauteur, largeur = cr.shape
            points = (session["points"][numero][POINTS_PAUME, :2] * [largeur, hauteur]).astype(np.int32)
            masque = np.zeros((hauteur, largeur), np.uint8)
            cv2.fillConvexPoly(masque, cv2.convexHull(points), 255)
            masque = cv2.erode(masque, np.ones((5, 5), np.uint8))
            x0, y0, x1, y1 = [int(v) for v in sc.rectangle_mediapipe(session["points"][numero], largeur, hauteur)]
            hors_main = np.ones((hauteur, largeur), bool)
            hors_main[max(0, y0 - 40):y1 + 40, max(0, x0 - 40):x1 + 40] = False
            paume.append(cr[masque > 0])
            fond.append(cr.ravel()[np.flatnonzero(hors_main.ravel())[::50]])
        numero += 1
    video.release()
    return np.concatenate(paume), np.concatenate(fond)


# --------------------------------------------------------------------- main

def main() -> int:
    sessions = sessions_pincements()
    manquantes = [nom for nom, _ in CONDITIONS if nom not in sessions]
    if manquantes:
        print("Enregistrements de pincements introuvables pour :", ", ".join(manquantes))
        print("Vérifie le dossier « donnees » et le fichier sessions.txt.")
        return 1
    DOSSIER_FIGURES.mkdir(parents=True, exist_ok=True)

    print("Choix des images (image dont l'IoU est le plus proche de la médiane de l'enregistrement)")
    choix = {}
    for nom, _ in CONDITIONS:
        session, reference, ious = recouvrements(sessions[nom])
        numero = image_mediane(ious)
        sans_region = sum(1 for v in ious.values() if v == 0.0)
        choix[nom] = (session, reference, numero, ious[numero])
        print(f"  {nom:14s} {sessions[nom].name} : image {numero}, IoU {ious[numero]:.2f} "
              f"(médiane sur {len(ious)} images avec main : {np.median(list(ious.values())):.2f} ; "
              f"IoU nul sur {100 * sans_region / len(ious):.0f} % d'entre elles)")

    # 1. Les étapes de la chaîne sur une image
    session, reference, numero, iou = choix[CONDITION_ETAPES]
    image = lire_image(sessions[CONDITION_ETAPES], numero)
    comparee, etapes = image_comparee(image, session, reference, numero)
    _, _, cr = sc.composantes_ycbcr(image)
    panneaux = [
        (image, "(a) Mirrored frame"),
        (cr, "(b) Cr component"),
        (etapes["peau"], f"(c) Threshold Cr >= {sc.SEUIL_CR}"),
        (etapes["peau_filtree"], "(d) Opening and closing"),
        (reference, "(e) Static-skin reference"),
        (etapes["mobile"], "(f) After subtraction"),
        (comparee, "(g) Region, contour and boxes"),
        (image_points(image, session, numero), "(h) Model landmarks, same frame"),
    ]
    cv2.imwrite(str(DOSSIER_FIGURES / "fig_etapes.png"), planche(panneaux, 4, (480, 270)))
    print(f"\nfig_etapes.png     : image {numero} de {sessions[CONDITION_ETAPES].name} (IoU {iou:.2f})")

    # 2. Une image par condition
    panneaux = []
    for nom, libelle in CONDITIONS:
        session, reference, numero, iou = choix[nom]
        image = lire_image(sessions[nom], numero)
        sombre = float(image.mean()) < 20.0
        comparee, etapes = image_comparee(image, session, reference, numero, epaisseur=4, gain=6.0 if sombre else 1.0)
        titre = f"{libelle}: IoU {iou:.2f} on this frame" if etapes["resultat"] is not None else f"{libelle}: no region found"
        if sombre:
            titre += " (image brightened x6 for display)"
        panneaux.append((comparee, titre))
    cv2.imwrite(str(DOSSIER_FIGURES / "fig_conditions.png"), planche(panneaux, 2, (720, 405), echelle=0.7))
    print("fig_conditions.png : une image par condition")

    # 3. Répartition de Cr dans la paume et dans le fond
    paume, fond = echantillons_cr(sessions[CONDITION_ETAPES])
    with open(DOSSIER_FIGURES / "histogramme_cr.csv", "w", newline="", encoding="utf-8") as fichier:
        ecrivain = csv.writer(fichier)
        ecrivain.writerow(["cr", "paume_pourcent", "fond_pourcent"])
        for valeur in range(int(min(paume.min(), fond.min())), int(max(paume.max(), fond.max())) + 1):
            ecrivain.writerow([valeur, f"{100 * float((paume == valeur).mean()):.2f}", f"{100 * float((fond == valeur).mean()):.2f}"])
    print(f"histogramme_cr.csv : {len(paume)} pixels de paume, {len(fond)} pixels de fond ({sessions[CONDITION_ETAPES].name})")
    print(f"  Cr >= {sc.SEUIL_CR} : {100 * float((paume >= sc.SEUIL_CR).mean()):.1f} % de la paume, "
          f"{100 * float((fond >= sc.SEUIL_CR).mean()):.1f} % du fond")
    print(f"\nFigures enregistrées dans {DOSSIER_FIGURES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
