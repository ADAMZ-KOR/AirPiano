"""Air Piano - Étape 3 : détection et affichage des points de la main.

Objectif : afficher en direct les 21 points de la main, l'état
« main absente » ou « prêt », et mesurer le coût du traitement.

Lancement (environnement virtuel activé) :
    python etapes/etape3_points_main.py
    python etapes/etape3_points_main.py --complexite 0   # modèle léger, pour comparer
    python etapes/etape3_points_main.py --camera 1       # si la caméra 0 n'est pas la bonne

Pour quitter : touche q ou Échap (la fenêtre vidéo doit être au premier plan).
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

# Ce script est rangé dans etapes/ : les modules du projet sont dans le dossier parent.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from affichage import ROUGE, VERT, dessiner_main, ecrire
from camera import Camera, afficher_aide_camera
from suivi_main import SuiviMain

NOM_FENETRE = "Air Piano - etape 3 : points de la main"
TOUCHE_ECHAP = 27
ECHECS_MAX = 30  # lectures ratées consécutives avant d'abandonner


def lire_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Points de la main pour Air Piano")
    parser.add_argument("--camera", type=int, default=0, help="numéro de la caméra (0 par défaut)")
    parser.add_argument("--complexite", type=int, default=1, choices=[0, 1],
                        help="0 = modèle léger, 1 = modèle complet (par défaut)")
    return parser.parse_args()


def main() -> int:
    args = lire_arguments()

    camera = Camera(numero=args.camera)
    if not camera.est_ouverte():
        afficher_aide_camera(args.camera, "etape3_points_main.py")
        return 1

    suivi = SuiviMain(complexite=args.complexite)

    # Compteurs pour le bilan final.
    nb_images = 0
    nb_avec_main = 0
    nb_pertes = 0          # passages de « main visible » à « main absente »
    durees_detection = []  # en millisecondes
    main_presente_avant = False

    nb_echecs = 0
    ips_lissees = 0.0
    debut = time.perf_counter()
    instant_precedent = debut
    largeur = hauteur = 0

    print("Montre ta main à la caméra. Clique sur la fenêtre vidéo, puis q ou Échap pour quitter.")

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
            hauteur, largeur = image.shape[:2]

            # --- Détection (on mesure son coût) ---
            avant = time.perf_counter()
            main_detectee = suivi.detecter(image)
            duree_ms = (time.perf_counter() - avant) * 1000.0
            durees_detection.append(duree_ms)

            # --- Statistiques ---
            if main_detectee is not None:
                nb_avec_main += 1
            elif main_presente_avant:
                nb_pertes += 1
            main_presente_avant = main_detectee is not None

            maintenant = time.perf_counter()
            duree_image = maintenant - instant_precedent
            instant_precedent = maintenant
            if duree_image > 0:
                ips = 1.0 / duree_image
                ips_lissees = ips if ips_lissees == 0 else 0.9 * ips_lissees + 0.1 * ips

            # --- Affichage ---
            if main_detectee is not None:
                dessiner_main(image, main_detectee)
                ecrire(image, "PRET", (15, 40), VERT, 1.0)
            else:
                ecrire(image, "MAIN ABSENTE", (15, 40), ROUGE, 1.0)

            ecrire(image, f"{ips_lissees:4.1f} images/s   detection {duree_ms:4.1f} ms",
                   (15, hauteur - 45))
            ecrire(image, "q ou Echap pour quitter", (15, hauteur - 15))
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
        suivi.fermer()
        camera.fermer()
        cv2.destroyAllWindows()

    duree = time.perf_counter() - debut
    print()
    print("=== Bilan ===")
    print(f"Modèle               : {'complet' if args.complexite == 1 else 'léger'} (complexité {args.complexite})")
    print(f"Image de travail     : {largeur} x {hauteur}")
    print(f"Images traitées      : {nb_images} en {duree:.1f} s")
    if nb_images > 0 and duree > 0:
        durees_triees = sorted(durees_detection)
        mediane = durees_triees[len(durees_triees) // 2]
        centile95 = durees_triees[min(len(durees_triees) - 1, int(0.95 * len(durees_triees)))]
        print(f"Cadence moyenne      : {nb_images / duree:.1f} images/s")
        print(f"Durée de détection   : médiane {mediane:.1f} ms, 95 % des images sous {centile95:.1f} ms")
        print(f"Main détectée        : {nb_avec_main} images sur {nb_images} "
              f"({100.0 * nb_avec_main / nb_images:.0f} %)")
        print(f"Pertes de la main    : {nb_pertes}")
    return 0 if nb_images > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
