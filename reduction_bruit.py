"""Air Piano - Étape 9b : réduction du bruit (méthode du TP3) appliquée au projet.

Partie A - comme au TP3, sur une image du projet :
    image de référence X (image nette de la webcam, en niveaux de gris)
    + bruit gaussien B de variance connue  ->  image bruitée Y = X + B
    puis trois filtres avec le même voisinage L x L : moyenneur, médian,
    adaptatif. On mesure l'erreur quadratique moyenne (MSE) et le PSNR.

Partie B - question propre au projet : dans les sessions sombres, la
main n'est pas toujours détectée. Un prétraitement de l'image (filtrage
du bruit, correction de luminosité) améliore-t-il la détection par
MediaPipe ? On rejoue les vidéos sombres avec chaque prétraitement et
on compte les images où la main est trouvée.

Lancement (environnement virtuel activé) :
    python reduction_bruit.py
Résultats dans resultats/reduction_bruit.txt
"""

import sys
from pathlib import Path

import cv2
import numpy as np

DOSSIER = Path(__file__).resolve().parent
DOSSIER_DONNEES = DOSSIER / "donnees"
DOSSIER_RESULTATS = DOSSIER / "resultats"


# ------------------------------------------------------------------ filtres

def filtre_moyenneur(image: np.ndarray, taille: int) -> np.ndarray:
    """Filtre passe-bas : chaque pixel devient la moyenne de son voisinage L x L."""
    return cv2.blur(image, (taille, taille))


def filtre_median(image: np.ndarray, taille: int) -> np.ndarray:
    """Filtre non linéaire : chaque pixel devient la médiane de son voisinage L x L."""
    return cv2.medianBlur(image, taille)


def filtre_adaptatif(image: np.ndarray, taille: int, variance_bruit=None) -> np.ndarray:
    """Filtre adaptatif du TP3 : Y_chap = mu + (sigma2 - nu2) / sigma2 * (Y - mu).

    mu et sigma2 sont la moyenne et la variance locales (voisinage L x L),
    nu2 la variance du bruit (à défaut, la moyenne des variances locales).
    Là où l'image varie beaucoup (contour), sigma2 est grand et le pixel est
    peu modifié ; dans une zone uniforme, il est remplacé par la moyenne.
    """
    y = image.astype(np.float64)
    moyenne = cv2.blur(y, (taille, taille))
    variance = np.maximum(cv2.blur(y * y, (taille, taille)) - moyenne ** 2, 0.0)
    if variance_bruit is None:
        variance_bruit = float(variance.mean())
    gain = np.maximum(variance - variance_bruit, 0.0) / np.maximum(variance, 1e-9)
    return np.clip(moyenne + gain * (y - moyenne), 0, 255).astype(np.uint8)


def mse_et_psnr(image: np.ndarray, reference: np.ndarray) -> tuple:
    """Erreur quadratique moyenne et rapport signal sur bruit crête (dB), images sur 8 bits."""
    difference = image.astype(np.float64) - reference.astype(np.float64)
    mse = float(np.mean(difference ** 2))
    psnr = float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)
    return mse, psnr


def corriger_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    """Éclaircit (gamma < 1) une image sombre : sortie = 255 * (entrée / 255) ** gamma."""
    table = np.array([255.0 * (i / 255.0) ** gamma for i in range(256)]).clip(0, 255).astype(np.uint8)
    return cv2.LUT(image, table)


# ----------------------------------------------------------------- partie A

def image_de_reference() -> np.ndarray:
    """Une image nette du projet : milieu de la première session éclairée, en niveaux de gris."""
    for chemin in sorted(DOSSIER_DONNEES.glob("session_*.mp4")):
        video = cv2.VideoCapture(str(chemin))
        nb = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        video.set(cv2.CAP_PROP_POS_FRAMES, nb // 2)
        lue, image = video.read()
        video.release()
        if lue and image.mean() > 40:   # on écarte les sessions sombres
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise FileNotFoundError("Aucune vidéo éclairée dans donnees/.")


def partie_a(ecrire) -> None:
    reference = image_de_reference()
    hasard = np.random.default_rng(0)   # graine fixée : résultats reproductibles
    ecrire("== Partie A : bruit gaussien ajouté à une image nette du projet ==")
    ecrire(f"Image de référence : {reference.shape[1]} x {reference.shape[0]} pixels, niveaux de gris")
    ecrire()
    ecrire(f"{'écart-type':>10} {'L':>3} {'bruitée':>10} {'moyenneur':>10} {'médian':>10} {'adaptatif':>10}"
           "   (PSNR en dB, plus grand = meilleur)")
    for ecart_type in (10, 20, 30):
        bruit = hasard.normal(0.0, ecart_type, reference.shape)
        bruitee = np.clip(reference + bruit, 0, 255).astype(np.uint8)
        _, psnr_bruitee = mse_et_psnr(bruitee, reference)
        for taille in (3, 5, 7):
            psnr = [mse_et_psnr(f, reference)[1] for f in (
                filtre_moyenneur(bruitee, taille), filtre_median(bruitee, taille),
                filtre_adaptatif(bruitee, taille, ecart_type ** 2))]
            ecrire(f"{ecart_type:>10} {taille:>3} {psnr_bruitee:>10.2f} {psnr[0]:>10.2f} "
                   f"{psnr[1]:>10.2f} {psnr[2]:>10.2f}")
    ecrire()


# ----------------------------------------------------------------- partie B

def taux_de_detection(chemin_video: Path, pretraitement) -> tuple:
    """Rejoue une vidéo dans MediaPipe après un prétraitement. Renvoie (images avec main, images)."""
    from suivi_main import SuiviMain

    suivi = SuiviMain()
    video = cv2.VideoCapture(str(chemin_video))
    nb = trouvees = 0
    while True:
        lue, image = video.read()
        if not lue:
            break
        nb += 1
        if suivi.detecter(pretraitement(image)) is not None:
            trouvees += 1
    video.release()
    suivi.fermer()
    return trouvees, nb


def par_canal(filtre, taille: int):
    """Applique un filtre en niveaux de gris à chacun des trois canaux d'une image couleur."""
    return lambda image: cv2.merge([filtre(canal, taille) for canal in cv2.split(image)])


def partie_b(ecrire) -> None:
    sombres = []
    for chemin in sorted(DOSSIER_DONNEES.glob("session_*.mp4")):
        video = cv2.VideoCapture(str(chemin))
        lue, image = video.read()
        video.release()
        if lue and image.mean() < 20:
            sombres.append(chemin)
    ecrire("== Partie B : détection de la main par MediaPipe sur les sessions sombres ==")
    if not sombres:
        ecrire("Aucune session sombre trouvée dans donnees/.")
        return
    ecrire("Vidéos rejouées : " + ", ".join(c.name for c in sombres))
    ecrire("(vidéos compressées : le taux sans prétraitement peut différer un peu de celui mesuré en direct)")
    ecrire()

    pretraitements = [
        ("aucun", lambda image: image),
        ("moyenneur 5 x 5", par_canal(filtre_moyenneur, 5)),
        ("médian 5 x 5", par_canal(filtre_median, 5)),
        ("adaptatif 5 x 5", par_canal(filtre_adaptatif, 5)),
        ("gamma 0,4", lambda image: corriger_gamma(image, 0.4)),
        ("gamma 0,4 puis médian 5 x 5", lambda image: par_canal(filtre_median, 5)(corriger_gamma(image, 0.4))),
    ]
    ecrire(f"{'prétraitement':<30}" + "".join(f"{c.name[17:-4]:>20}" for c in sombres) + f"{'ensemble':>12}")
    for nom, fonction in pretraitements:
        resultats = [taux_de_detection(c, fonction) for c in sombres]
        total_trouvees = sum(r[0] for r in resultats)
        total = sum(r[1] for r in resultats)
        ecrire(f"{nom:<30}" + "".join(f"{100.0 * t / n:>19.1f}%" for t, n in resultats)
               + f"{100.0 * total_trouvees / total:>11.1f}%")
    ecrire()
    ecrire("Lecture : part des images où MediaPipe détecte une main.")


def main() -> int:
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    lignes = []

    def ecrire(texte: str = "") -> None:
        print(texte, flush=True)
        lignes.append(texte)

    ecrire("Air Piano - réduction du bruit")
    ecrire()
    partie_a(ecrire)
    partie_b(ecrire)
    (DOSSIER_RESULTATS / "reduction_bruit.txt").write_text("\n".join(lignes) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
