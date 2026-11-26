"""Air Piano - Étape 2 : test de la webcam.

Objectif : vérifier que la webcam intégrée s'ouvre, afficher son image
en miroir et mesurer la cadence réelle (images par seconde).

Lancement (environnement virtuel activé) :
    python etapes/etape2_test_webcam.py
    python etapes/etape2_test_webcam.py --camera 1     # si la caméra 0 n'est pas la bonne

Pour quitter : touche q ou Échap (la fenêtre vidéo doit être au premier plan).
"""

import argparse
import sys
import time

import cv2

NOM_FENETRE = "Air Piano - test webcam"
TOUCHE_ECHAP = 27
ECHECS_MAX = 30  # lectures ratées consécutives avant d'abandonner


def lire_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test de la webcam pour Air Piano")
    parser.add_argument("--camera", type=int, default=0, help="numéro de la caméra (0 par défaut)")
    parser.add_argument("--largeur", type=int, default=1280, help="largeur demandée en pixels")
    parser.add_argument("--hauteur", type=int, default=720, help="hauteur demandée en pixels")
    return parser.parse_args()


def ouvrir_camera(numero: int, largeur: int, hauteur: int) -> cv2.VideoCapture:
    # Sur macOS, AVFoundation est le système natif d'accès aux caméras.
    if sys.platform == "darwin":
        camera = cv2.VideoCapture(numero, cv2.CAP_AVFOUNDATION)
    else:
        camera = cv2.VideoCapture(numero)

    # Ce sont des demandes : la caméra choisit la résolution la plus proche
    # qu'elle sait fournir. On relira la résolution réelle sur les images.
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, largeur)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, hauteur)
    return camera


def ecrire(image, texte: str, ligne: int) -> None:
    """Écrit une ligne de texte lisible sur n'importe quel fond.

    Les polices d'OpenCV ne connaissent pas les accents : texte en ASCII.
    """
    position = (15, 35 + 32 * ligne)
    cv2.putText(image, texte, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, texte, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)


def main() -> int:
    args = lire_arguments()
    camera = ouvrir_camera(args.camera, args.largeur, args.hauteur)

    if not camera.isOpened():
        print(f"Impossible d'ouvrir la caméra {args.camera}.")
        print("- Autorise le Terminal : Réglages Système > Confidentialité et sécurité > Appareil photo,")
        print("  puis quitte complètement le Terminal (Cmd+Q) et relance-le.")
        print("- Ferme les applications qui utilisent la webcam (FaceTime, Zoom, Teams...).")
        print("- Essaie un autre numéro : python etapes/etape2_test_webcam.py --camera 1")
        return 1

    nb_images = 0
    nb_echecs = 0
    ips_lissees = 0.0
    debut = time.perf_counter()
    instant_precedent = debut
    largeur_reelle = hauteur_reelle = 0

    print("Webcam ouverte. Clique sur la fenêtre vidéo, puis appuie sur q ou Échap pour quitter.")

    try:
        while True:
            lue, image = camera.read()
            if not lue:
                nb_echecs += 1
                if nb_echecs >= ECHECS_MAX:
                    print("La caméra ne renvoie plus d'image. Arrêt.")
                    break
                continue
            nb_echecs = 0
            nb_images += 1

            # Effet miroir : retournement horizontal, pour que la main qui va
            # vers la droite aille aussi vers la droite à l'écran.
            image = cv2.flip(image, 1)
            hauteur_reelle, largeur_reelle = image.shape[:2]

            # Cadence instantanée, lissée pour que l'affichage ne saute pas.
            maintenant = time.perf_counter()
            duree_image = maintenant - instant_precedent
            instant_precedent = maintenant
            if duree_image > 0:
                ips = 1.0 / duree_image
                ips_lissees = ips if ips_lissees == 0 else 0.9 * ips_lissees + 0.1 * ips

            ecrire(image, f"{largeur_reelle} x {hauteur_reelle}  -  {ips_lissees:4.1f} images/s", 0)
            ecrire(image, "Image en miroir  -  q ou Echap pour quitter", 1)
            cv2.imshow(NOM_FENETRE, image)

            touche = cv2.waitKey(1) & 0xFF
            if touche in (ord("q"), ord("Q"), TOUCHE_ECHAP):
                break
            # Fenêtre fermée avec le bouton rouge.
            if nb_images > 5 and cv2.getWindowProperty(NOM_FENETRE, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass  # Ctrl+C dans le Terminal : on sort proprement.
    finally:
        camera.release()
        cv2.destroyAllWindows()

    duree = time.perf_counter() - debut
    print()
    print("=== Bilan ===")
    print(f"Caméra            : {args.camera}")
    print(f"Résolution réelle : {largeur_reelle} x {hauteur_reelle}")
    print(f"Images affichées  : {nb_images} en {duree:.1f} s")
    if duree > 0 and nb_images > 0:
        print(f"Cadence moyenne   : {nb_images / duree:.1f} images/s")
    return 0 if nb_images > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
