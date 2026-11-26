"""Air Piano - Étape 4 : clavier virtuel et sélection des touches.

Objectif : afficher les sept touches, sélectionner celle qui se trouve
sous l'index (position lissée, sélection stabilisée) et adapter la zone
de jeu par une courte calibration. Aucun son à cette étape.

Lancement (environnement virtuel activé) :
    python etapes/etape4_clavier.py
    python etapes/etape4_clavier.py --camera 1       # si la caméra 0 n'est pas la bonne

Touches du clavier de l'ordinateur (fenêtre vidéo au premier plan) :
    c : calibrer (balayer la main de gauche à droite pendant 5 secondes)
    r : revenir à la zone par défaut
    d : afficher ou masquer le squelette et le point brut
    q ou Échap : quitter
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

# Ce script est rangé dans etapes/ : les modules du projet sont dans le dossier parent.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from affichage import (JAUNE, ROUGE, VERT, dessiner_clavier, dessiner_curseur, dessiner_main,
                       ecrire, ecrire_a_droite)
from camera import Camera, afficher_aide_camera
from clavier import NOTES, Clavier
from lissage import FiltrePoint
from suivi_main import INDEX_BOUT, SuiviMain

NOM_FENETRE = "Air Piano - etape 4 : clavier"
TOUCHE_ECHAP = 27
ECHECS_MAX = 30                # lectures ratées consécutives avant d'abandonner
DUREE_CALIBRATION = 5.0        # secondes
DUREE_MESSAGE = 3.0            # secondes d'affichage d'un message
FICHIER_CALIBRATION = Path(__file__).resolve().parent.parent / "calibration.json"


def lire_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clavier virtuel pour Air Piano")
    parser.add_argument("--camera", type=int, default=0, help="numéro de la caméra (0 par défaut)")
    parser.add_argument("--complexite", type=int, default=1, choices=[0, 1],
                        help="0 = modèle léger, 1 = modèle complet (par défaut)")
    return parser.parse_args()


def main() -> int:
    args = lire_arguments()

    camera = Camera(numero=args.camera)
    if not camera.est_ouverte():
        afficher_aide_camera(args.camera, "etape4_clavier.py")
        return 1

    suivi = SuiviMain(complexite=args.complexite)
    filtre = FiltrePoint()
    clavier = Clavier()
    if clavier.charger(FICHIER_CALIBRATION):
        print(f"Calibration rechargée : zone de {clavier.gauche:.2f} à {clavier.droite:.2f}.")

    afficher_details = True
    fin_calibration = None      # instant de fin si une calibration est en cours
    positions_calibration = []
    message, fin_message = "", 0.0

    # Compteurs pour le bilan final.
    nb_images = nb_avec_main = nb_changements = 0
    touche_precedente = None

    nb_echecs = 0
    ips_lissees = 0.0
    debut = time.perf_counter()
    instant_precedent = debut
    largeur = hauteur = 0

    print("Déplace ton index au-dessus du clavier. c : calibrer, r : zone par défaut, "
          "d : détails, q : quitter.")

    try:
        while True:
            image = camera.lire()
            if image is None:
                nb_echecs += 1
                if nb_echecs >= ECHECS_MAX:
                    print("La caméra ne renvoie plus d'image. Arrêt.")
                    break
                continue
            nb_echecs = 0
            nb_images += 1
            instant = time.perf_counter()  # instant de l'image, utilisé par le lissage
            hauteur, largeur = image.shape[:2]

            # --- Détection de la main ---
            main_detectee = suivi.detecter(image)
            duree_ms = (time.perf_counter() - instant) * 1000.0

            # --- Lissage de l'index et sélection de la touche ---
            if main_detectee is None:
                filtre.reinitialiser()
                index_brut = index = None
                touche = clavier.mettre_a_jour(None)
            else:
                nb_avec_main += 1
                index_brut = main_detectee.points[INDEX_BOUT]
                index = filtre.filtrer(index_brut, instant)
                touche = clavier.mettre_a_jour(index[0] / largeur)

            if touche is not None and touche != touche_precedente:
                nb_changements += 1
            touche_precedente = touche

            # --- Calibration en cours ---
            en_calibration = fin_calibration is not None
            if en_calibration:
                if index is not None:
                    positions_calibration.append(float(index[0]) / largeur)
                if instant >= fin_calibration:
                    if clavier.calibrer_depuis_balayage(positions_calibration):
                        clavier.sauvegarder(FICHIER_CALIBRATION)
                        message = "Calibration enregistree"
                    else:
                        message = "Calibration refusee : balayage trop court"
                    fin_message = instant + DUREE_MESSAGE
                    fin_calibration = None
                    en_calibration = False

            # --- Cadence ---
            duree_image = instant - instant_precedent
            instant_precedent = instant
            if duree_image > 0:
                ips = 1.0 / duree_image
                ips_lissees = ips if ips_lissees == 0 else 0.9 * ips_lissees + 0.1 * ips

            # --- Affichage ---
            if main_detectee is not None and afficher_details:
                dessiner_main(image, main_detectee, pouce_et_index=False)
            dessiner_clavier(image, clavier, None if en_calibration else touche,
                             attenue=en_calibration)
            if index is not None:
                dessiner_curseur(image, index, index_brut if afficher_details else None)

            if main_detectee is None:
                ecrire(image, "MAIN ABSENTE", (15, 40), ROUGE, 1.0)
            else:
                ecrire(image, "PRET", (15, 40), VERT, 1.0)

            if en_calibration:
                restant = max(0.0, fin_calibration - instant)
                ecrire(image, f"CALIBRATION : balaye de gauche a droite ({restant:.0f} s)",
                       (15, 80), JAUNE, 0.8)
            elif instant < fin_message:
                ecrire(image, message, (15, 80), JAUNE, 0.8)
            else:
                ecrire(image, "c calibrer   r zone par defaut   d details   q quitter",
                       (15, 75), echelle=0.55)

            nom = NOTES[touche] if touche is not None and not en_calibration else "-"
            ecrire_a_droite(image, f"Touche : {nom}", 40, echelle=1.0)
            ecrire_a_droite(image, f"{ips_lissees:4.1f} images/s  {duree_ms:4.1f} ms", 75,
                            echelle=0.55)
            cv2.imshow(NOM_FENETRE, image)

            # --- Clavier de l'ordinateur ---
            code = cv2.waitKey(1) & 0xFF
            if code in (ord("q"), ord("Q"), TOUCHE_ECHAP):
                break
            if code in (ord("c"), ord("C")) and not en_calibration:
                positions_calibration = []
                fin_calibration = time.perf_counter() + DUREE_CALIBRATION
            elif code in (ord("r"), ord("R")):
                clavier.zone_par_defaut()
                clavier.sauvegarder(FICHIER_CALIBRATION)
                fin_calibration = None
                message, fin_message = "Zone par defaut", time.perf_counter() + DUREE_MESSAGE
            elif code in (ord("d"), ord("D")):
                afficher_details = not afficher_details
            # Fenêtre fermée avec le bouton rouge.
            if nb_images > 5 and cv2.getWindowProperty(NOM_FENETRE, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass  # Ctrl+C dans le Terminal : on sort proprement.
    finally:
        suivi.fermer()
        camera.fermer()
        cv2.destroyAllWindows()

    duree = time.perf_counter() - debut
    print()
    print("=== Bilan ===")
    print(f"Image de travail      : {largeur} x {hauteur}")
    print(f"Zone du clavier       : de {clavier.gauche:.2f} à {clavier.droite:.2f} de la largeur")
    print(f"Images traitées       : {nb_images} en {duree:.1f} s")
    if nb_images > 0 and duree > 0:
        print(f"Cadence moyenne       : {nb_images / duree:.1f} images/s")
        print(f"Main détectée         : {nb_avec_main} images sur {nb_images} "
              f"({100.0 * nb_avec_main / nb_images:.0f} %)")
        print(f"Changements de touche : {nb_changements}")
    return 0 if nb_images > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
