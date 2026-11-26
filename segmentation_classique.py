"""Air Piano - Étape 9a : segmentation classique de la main, comparée à l'IA.

Cette étude applique à la main la chaîne vue en cours (celle du
mini-projet « banquise ») :

    image -> YCbCr -> histogramme -> seuillage -> morphologie
          -> image de référence et soustraction -> contour de Prewitt
          -> mesure (surface) -> image « en réalité augmentée » -> séquence

Correspondance avec le mini-projet :
- zone complète de glace  <->  toute la peau visible (visage, bras, main) ;
- continent (référence)   <->  la peau qui ne bouge pas (visage, cou) ;
- banquise                <->  la main, obtenue par soustraction.

Ce que l'on compare à l'IA (MediaPipe Hands) : uniquement la
LOCALISATION de la main. La segmentation donne une région et un
contour ; elle ne donne pas les 21 points des doigts et ne peut donc pas
reconnaître le pincement à elle seule.

Référence de la comparaison : le rectangle englobant les 21 points de
MediaPipe, enregistrés par collecte.py. Ce n'est pas une vérité terrain
annotée à la main : c'est la méthode utilisée par l'application.

Lancement (environnement virtuel activé) :
    python segmentation_classique.py
Résultats dans le dossier « resultats ».
"""

import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from caracteristiques import charger_session

DOSSIER = Path(__file__).resolve().parent
DOSSIER_DONNEES = DOSSIER / "donnees"
DOSSIER_RESULTATS = DOSSIER / "resultats"

# Composante retenue : la chrominance rouge Cr, sur 8 bits.
# Seuil choisi après observation des histogrammes sur les vidéos du projet (25 novembre 2026,
# éclairage par lampe) : la paume a un Cr médian de 150, le fond un Cr inférieur à 140 pour
# 95 % de ses pixels. Le seuil est placé juste au-dessus du fond.
SEUIL_CR = 141

# Pour comparaison : bornes de la couleur de peau de Chai et Ngan (IEEE Trans. CSVT, 1999),
# Cb de 77 à 127 et Cr de 133 à 173. Sur ces vidéos, elles acceptent aussi le mur.
CB_MIN, CB_MAX = 77, 127
CR_MIN, CR_MAX = 133, 173

TAILLE_ELEMENT = 7          # élément structurant (ellipse 7 x 7) pour l'ouverture et la fermeture
AIRE_MIN = 1500             # en pixels : en dessous, on considère qu'aucune main n'est trouvée
SEUIL_STATIQUE = 0.5        # un pixel « peau » dans plus de 50 % des images appartient à la référence
DILATATION_REFERENCE = 15   # marge (pixels) autour de la référence, pour absorber les petits mouvements de tête
MARGE_RECTANGLE = 0.15      # le rectangle des 21 points est agrandi de 15 % : les points sont au centre des doigts

# Masques de Prewitt (cours « filtrage avancé »).
PREWITT_H = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
PREWITT_V = PREWITT_H.T


# ----------------------------------------------------------- chaîne classique

def composantes_ycbcr(image_bgr: np.ndarray) -> tuple:
    """Renvoie les trois composantes Y (luminance), Cb et Cr (chrominances)."""
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)   # OpenCV range dans l'ordre Y, Cr, Cb
    return ycrcb[:, :, 0], ycrcb[:, :, 2], ycrcb[:, :, 1]


def binariser_peau(image_bgr: np.ndarray) -> np.ndarray:
    """Image binaire (0 ou 255) par seuillage de la composante Cr.

    Pourquoi Cr : la peau contient plus de rouge que le décor, et la
    chrominance dépend moins de l'éclairement que la luminance Y.
    Limites constatées : une main surexposée devient blanche et perd sa
    chrominance ; sans lumière, les chrominances ne portent plus
    d'information et le seuillage échoue.
    """
    _, _, cr = composantes_ycbcr(image_bgr)
    return (cr >= SEUIL_CR).astype(np.uint8) * 255


def binariser_peau_otsu(image_bgr: np.ndarray) -> np.ndarray:
    """Variante : seuil de Cr choisi automatiquement par la méthode d'Otsu, image par image."""
    _, _, cr = composantes_ycbcr(image_bgr)
    _, masque = cv2.threshold(cr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return masque


def binariser_peau_litterature(image_bgr: np.ndarray) -> np.ndarray:
    """Variante : bornes fixes de la littérature dans le plan (Cb, Cr)."""
    _, cb, cr = composantes_ycbcr(image_bgr)
    masque = (cb >= CB_MIN) & (cb <= CB_MAX) & (cr >= CR_MIN) & (cr <= CR_MAX)
    return masque.astype(np.uint8) * 255


# La chaîne utilise cette fonction ; main() la remplace pour comparer les variantes.
BINARISER = binariser_peau


def filtrer_morphologie(masque: np.ndarray, taille: int = TAILLE_ELEMENT) -> np.ndarray:
    """Ouverture (retire les pixels isolés) puis fermeture (bouche les trous)."""
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (taille, taille))
    masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, element)
    return cv2.morphologyEx(masque, cv2.MORPH_CLOSE, element)


def reference_peau_statique(chemin_video: Path, pas: int = 5) -> np.ndarray:
    """Image de référence : la peau qui ne bouge pas (visage, cou).

    C'est l'équivalent de l'image du continent sans banquise. Comme on n'a
    pas d'image « sans la main », on la calcule : un pixel classé « peau »
    dans plus de la moitié des images de la séquence appartient à un objet
    immobile. Le résultat est dilaté pour tolérer les petits mouvements.
    """
    video = cv2.VideoCapture(str(chemin_video))
    somme, nb, numero = None, 0, 0
    while True:
        lue, image = video.read()
        if not lue:
            break
        if numero % pas == 0:
            masque = filtrer_morphologie(BINARISER(image)) > 0
            somme = masque.astype(np.float32) if somme is None else somme + masque
            nb += 1
        numero += 1
    video.release()
    if somme is None:
        raise ValueError(f"Vidéo illisible : {chemin_video.name}")
    statique = ((somme / nb) > SEUIL_STATIQUE).astype(np.uint8) * 255
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                        (2 * DILATATION_REFERENCE + 1, 2 * DILATATION_REFERENCE + 1))
    return cv2.dilate(statique, element)


def plus_grande_region(masque: np.ndarray):
    """Garde la plus grande région connexe. Renvoie (masque, aire, rectangle, centre) ou None."""
    nb, etiquettes, stats, centres = cv2.connectedComponentsWithStats(masque, connectivity=8)
    if nb <= 1:
        return None
    numero = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    aire = int(stats[numero, cv2.CC_STAT_AREA])
    if aire < AIRE_MIN:
        return None
    x, y = stats[numero, cv2.CC_STAT_LEFT], stats[numero, cv2.CC_STAT_TOP]
    largeur, hauteur = stats[numero, cv2.CC_STAT_WIDTH], stats[numero, cv2.CC_STAT_HEIGHT]
    region = (etiquettes == numero).astype(np.uint8) * 255
    return region, aire, (float(x), float(y), float(x + largeur), float(y + hauteur)), centres[numero]


def contour_prewitt(masque: np.ndarray) -> np.ndarray:
    """Points de contour d'une image binaire : module du gradient de Prewitt non nul."""
    image = (masque > 0).astype(np.float32)
    gh = cv2.filter2D(image, cv2.CV_32F, PREWITT_H)
    gv = cv2.filter2D(image, cv2.CV_32F, PREWITT_V)
    return np.sqrt(gh ** 2 + gv ** 2) > 0


def image_augmentee(image_bgr: np.ndarray, region, contour, texte: str = "") -> np.ndarray:
    """Superpose à l'image un film transparent sur la région, son contour et un texte."""
    sortie = image_bgr.copy()
    if region is not None:
        film = sortie.copy()
        film[region > 0] = (120, 255, 120)
        sortie = cv2.addWeighted(film, 0.35, sortie, 0.65, 0.0)
        sortie[contour] = (0, 200, 0)
    if texte:
        cv2.putText(sortie, texte, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(sortie, texte, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return sortie


def segmenter_main(image_bgr: np.ndarray, reference: np.ndarray) -> dict:
    """Chaîne complète sur une image. Renvoie les images intermédiaires et le résultat."""
    peau = BINARISER(image_bgr)
    peau_filtree = filtrer_morphologie(peau)
    mobile = cv2.bitwise_and(peau_filtree, cv2.bitwise_not(reference))   # peau - référence
    mobile = filtrer_morphologie(mobile)
    resultat = plus_grande_region(mobile)
    return {"peau": peau, "peau_filtree": peau_filtree, "mobile": mobile, "resultat": resultat}


# ------------------------------------------------------- comparaison avec l'IA

def rectangle_mediapipe(points_norm: np.ndarray, largeur: int, hauteur: int) -> tuple:
    """Rectangle englobant les 21 points de MediaPipe, agrandi d'une marge."""
    xs, ys = points_norm[:, 0] * largeur, points_norm[:, 1] * hauteur
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    mx, my = MARGE_RECTANGLE * (x1 - x0), MARGE_RECTANGLE * (y1 - y0)
    return (max(0.0, x0 - mx), max(0.0, y0 - my), min(largeur, x1 + mx), min(hauteur, y1 + my))


def recouvrement(a: tuple, b: tuple) -> float:
    """Indice de recouvrement de deux rectangles : aire de l'intersection / aire de l'union."""
    largeur = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    hauteur = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = largeur * hauteur
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def traiter_session(chemin_csv: Path, enregistrer_video: bool = False) -> dict:
    """Applique la chaîne classique à toute une session et la compare à MediaPipe."""
    chemin_video = chemin_csv.with_suffix(".mp4")
    session = charger_session(chemin_csv)
    reference = reference_peau_statique(chemin_video)

    video = cv2.VideoCapture(str(chemin_video))
    sortie_video = None
    lignes, durees = [], []
    numero = 0
    while True:
        lue, image = video.read()
        if not lue or numero >= len(session["t"]):
            break
        hauteur, largeur = image.shape[:2]

        debut = time.perf_counter()
        etapes = segmenter_main(image, reference)
        durees.append((time.perf_counter() - debut) * 1000.0)
        resultat = etapes["resultat"]

        main_ia = bool(session["main"][numero])
        iou = distance = float("nan")
        centre_dans_region = False
        if main_ia:
            points = session["points"][numero]
            rect_ia = rectangle_mediapipe(points, largeur, hauteur)
            centre_ia = np.array([(rect_ia[0] + rect_ia[2]) / 2, (rect_ia[1] + rect_ia[3]) / 2])
            taille_ia = max(rect_ia[2] - rect_ia[0], rect_ia[3] - rect_ia[1])
            if resultat is not None:
                region, _, rect, centre = resultat
                iou = recouvrement(rect, rect_ia)
                distance = float(np.linalg.norm(centre - centre_ia)) / taille_ia
                cx, cy = int(min(centre_ia[0], largeur - 1)), int(min(centre_ia[1], hauteur - 1))
                centre_dans_region = bool(region[cy, cx] > 0)

        lignes.append({
            "t": float(session["t"][numero]), "main_ia": int(main_ia),
            "main_classique": int(resultat is not None),
            "aire": resultat[1] if resultat is not None else 0,
            "iou": iou, "distance": distance, "centre_dans_region": int(centre_dans_region),
        })

        if enregistrer_video:
            if sortie_video is None:
                DOSSIER_RESULTATS.mkdir(exist_ok=True)
                sortie_video = cv2.VideoWriter(
                    str(DOSSIER_RESULTATS / (chemin_csv.stem + "_segmentation.mp4")),
                    cv2.VideoWriter_fourcc(*"mp4v"), 18.0, (largeur, hauteur))
            if resultat is not None:
                augmentee = image_augmentee(image, resultat[0], contour_prewitt(resultat[0]),
                                            f"surface : {resultat[1]} pixels")
            else:
                augmentee = image_augmentee(image, None, None, "aucune region")
            sortie_video.write(augmentee)
        numero += 1
    video.release()
    if sortie_video is not None:
        sortie_video.release()

    return {"nom": chemin_csv.name, "type": session["type"], "lignes": lignes,
            "duree_ms": float(np.median(durees)) if durees else float("nan")}


def resumer(session: dict) -> dict:
    """Indicateurs d'une session, calculés sur les images où MediaPipe voit la main."""
    lignes = session["lignes"]
    avec_ia = [ligne for ligne in lignes if ligne["main_ia"]]
    sans_ia = [ligne for ligne in lignes if not ligne["main_ia"]]
    trouvees = [ligne for ligne in avec_ia if ligne["main_classique"]]
    ious = np.array([ligne["iou"] for ligne in trouvees])
    distances = np.array([ligne["distance"] for ligne in trouvees])
    nb = max(len(avec_ia), 1)
    return {
        "images": len(lignes),
        "main_ia": len(avec_ia),
        "taux_ia": len(avec_ia) / max(len(lignes), 1),
        "region_trouvee": len(trouvees) / nb,
        "iou_median": float(np.median(ious)) if len(ious) else float("nan"),
        "iou_sup_05": float((ious > 0.5).sum()) / nb,
        "centre_dans_region": sum(ligne["centre_dans_region"] for ligne in avec_ia) / nb,
        "distance_mediane": float(np.median(distances)) if len(distances) else float("nan"),
        "region_sans_main_ia": (sum(ligne["main_classique"] for ligne in sans_ia) / len(sans_ia)
                                if sans_ia else float("nan")),
        "duree_ms": session["duree_ms"],
    }


def lire_conditions() -> dict:
    conditions = {}
    fiche = DOSSIER_DONNEES / "sessions.txt"
    if fiche.exists():
        for ligne in fiche.read_text(encoding="utf-8").splitlines():
            morceaux = [m.strip() for m in ligne.split("|")]
            if len(morceaux) >= 6:
                conditions[morceaux[0]] = morceaux[5] or "sans note"
    return conditions


def main() -> int:
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    conditions = lire_conditions()
    texte = []

    def ecrire(ligne: str = "") -> None:
        print(ligne)
        texte.append(ligne)

    ecrire("Air Piano - segmentation classique de la main comparée à MediaPipe Hands")
    ecrire(f"Binarisation : Cr >= {SEUIL_CR} ; élément structurant {TAILLE_ELEMENT} x {TAILLE_ELEMENT} ; "
           f"aire minimale {AIRE_MIN} pixels")
    ecrire()
    ecrire(f"{'session':<40} {'condition':<14} {'main IA':>8} {'région':>8} {'IoU méd.':>9} "
           f"{'IoU>0,5':>8} {'centre':>7} {'dist.':>6} {'fausses':>8} {'ms':>6}")

    chemins = []
    with open(DOSSIER_RESULTATS / "segmentation_classique.csv", "w", newline="",
              encoding="utf-8") as fichier:
        tableau = csv.writer(fichier)
        tableau.writerow(["session", "condition", "t", "main_ia", "main_classique", "aire", "iou",
                          "distance", "centre_dans_region"])
        for chemin_csv in sorted(DOSSIER_DONNEES.glob("session_*.csv")):
            if "interrompue" in chemin_csv.name:
                continue
            try:
                session = traiter_session(chemin_csv, enregistrer_video=True)
            except ValueError as erreur:
                ecrire(f"{chemin_csv.name:<40} ignorée ({erreur})")
                continue
            chemins.append(chemin_csv)
            condition = conditions.get(chemin_csv.name, "sans note")
            r = resumer(session)
            ecrire(f"{chemin_csv.name[8:-4]:<40} {condition:<14} {100 * r['taux_ia']:>7.0f}% "
                   f"{100 * r['region_trouvee']:>7.0f}% {r['iou_median']:>9.2f} "
                   f"{100 * r['iou_sup_05']:>7.0f}% {100 * r['centre_dans_region']:>6.0f}% "
                   f"{r['distance_mediane']:>6.2f} {100 * r['region_sans_main_ia']:>7.0f}% "
                   f"{r['duree_ms']:>6.1f}")
            for ligne in session["lignes"]:
                tableau.writerow([chemin_csv.name, condition, f"{ligne['t']:.3f}", ligne["main_ia"],
                                  ligne["main_classique"], ligne["aire"],
                                  "" if np.isnan(ligne["iou"]) else f"{ligne['iou']:.3f}",
                                  "" if np.isnan(ligne["distance"]) else f"{ligne['distance']:.3f}",
                                  ligne["centre_dans_region"]])

    ecrire()
    ecrire("Lecture des colonnes (pourcentages calculés sur les images où MediaPipe voit la main) :")
    ecrire("  main IA  : part des images où MediaPipe détecte la main")
    ecrire("  région   : part de ces images où la chaîne classique trouve une région")
    ecrire("  IoU méd. : recouvrement médian entre le rectangle classique et celui de MediaPipe")
    ecrire("  IoU>0,5  : part des images où ce recouvrement dépasse 0,5")
    ecrire("  centre   : part des images où le centre de la main (MediaPipe) tombe dans la région")
    ecrire("  dist.    : distance médiane entre les deux centres, en tailles de main")
    ecrire("  fausses  : part des images SANS main selon MediaPipe où la chaîne classique trouve une région")
    ecrire("  ms       : durée médiane de la chaîne classique par image, sur cette machine")

    # Comparaison des façons de choisir le seuil (même chaîne, seule la binarisation change).
    global BINARISER
    ecrire()
    ecrire("Choix du seuil : recouvrement médian (IoU) par session, pour trois binarisations")
    ecrire(f"{'binarisation':<34}" + "".join(f"{conditions.get(c.name, '?')[:12]:>14}" for c in chemins))
    for nom, fonction in [(f"Cr >= {SEUIL_CR} (retenu)", binariser_peau),
                          ("Cr, seuil d'Otsu", binariser_peau_otsu),
                          ("bornes Cb/Cr de la littérature", binariser_peau_litterature)]:
        BINARISER = fonction
        valeurs = [resumer(traiter_session(c))["iou_median"] for c in chemins]
        ecrire(f"{nom:<34}" + "".join(f"{v:>14.2f}" for v in valeurs))
    BINARISER = binariser_peau
    (DOSSIER_RESULTATS / "segmentation_classique.txt").write_text("\n".join(texte) + "\n",
                                                                  encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
