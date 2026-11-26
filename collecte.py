"""Air Piano - Étape 8a : enregistrement d'exemples étiquetés.

Objectif : constituer un jeu de données pour entraîner et évaluer une
couche décisionnelle par apprentissage automatique, et pour mesurer la
méthode par seuils sur les mêmes gestes.

L'étiquetage ne demande aucune saisie : c'est le TYPE de session qui
donne la vérité.

- Session « pincements » (exemples positifs) : toutes les 2 secondes,
  un signal demande UN pincement sur une touche tirée au hasard. On
  sait donc qu'il y a exactement un geste volontaire par créneau de
  2 secondes, sans se servir d'aucun seuil pour le savoir.
- Session « pieges » (exemples négatifs) : une suite de consignes fait
  faire des gestes qui ne sont PAS des pincements volontaires (main à
  moitié fermée, poing, main de profil...). Toute note déclenchée
  pendant une telle session est un déclenchement involontaire.

Chaque session produit, dans le dossier « donnees » :
- un fichier .csv : une ligne par image, avec les 21 points de la main ;
- un fichier .mp4 : la vidéo en miroir, sans aucun dessin par-dessus.
Les sessions sont des unités indépendantes : l'entraînement et
l'évaluation se feront sur des sessions différentes.

Lancement (environnement virtuel activé) :
    python collecte.py pincements
    python collecte.py pieges
    python collecte.py pincements --nombre 30 --note "lampe allumee, 60 cm"

Pour interrompre : q ou Échap (la session est alors marquée « interrompue »).
"""

import argparse
import csv
import random
import sys
from datetime import datetime
from pathlib import Path

import cv2

from affichage import JAUNE, ROUGE, VERT, dessiner_clavier, dessiner_main, ecrire, ecrire_a_droite
from camera import Camera, afficher_aide_camera
from clavier import NOTES, Clavier
from pincement import mesurer_pincement
from son import Synthe
from suivi_main import NB_POINTS, SuiviMain

NOM_FENETRE = "Air Piano - collecte"
TOUCHE_ECHAP = 27
ECHECS_MAX = 30
DUREE_PREPARATION = 4.0     # secondes avant le premier signal
DUREE_SIGNAL = 0.7          # durée d'affichage du mot « PINCE » (s)
DOSSIER = Path(__file__).resolve().parent
FICHIER_CALIBRATION = DOSSIER / "calibration.json"
DOSSIER_DONNEES = DOSSIER / "donnees"

# Consignes des sessions « pieges » : des gestes qui ne sont pas des pincements volontaires.
# Sans accents (affichage OpenCV).
CONSIGNES_PIEGES = [
    "Main ouverte : promene-la sur toutes les touches",
    "Main detendue, doigts a moitie fermes : deplace-la",
    "Pouce et index tres proches, SANS se toucher",
    "Ferme le poing puis ouvre, plusieurs fois",
    "Tourne la main : paume, profil, dos",
    "Pointe l'index, pouce replie contre la main",
    "Sors la main du champ et reviens, plusieurs fois",
    "Bouge vite, puis touche ton visage",
]


def lire_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enregistrement d'exemples pour Air Piano")
    parser.add_argument("type", choices=["pincements", "pieges"], help="type de session")
    parser.add_argument("--nombre", type=int, default=20,
                        help="nombre de pincements demandés (session pincements, par défaut 20)")
    parser.add_argument("--periode", type=float, default=2.0,
                        help="secondes entre deux signaux (session pincements, par défaut 2.0)")
    parser.add_argument("--duree-consigne", type=float, default=7.0,
                        help="secondes par consigne (session pieges, par défaut 7.0)")
    parser.add_argument("--note", type=str, default="",
                        help="commentaire libre sur les conditions (éclairage, distance, fond...)")
    parser.add_argument("--camera", type=int, default=0, help="numéro de la caméra (0 par défaut)")
    parser.add_argument("--sans-video", action="store_true", help="ne pas enregistrer la vidéo")
    return parser.parse_args()


def main() -> int:
    args = lire_arguments()

    camera = Camera(numero=args.camera)
    if not camera.est_ouverte():
        afficher_aide_camera(args.camera, "collecte.py")
        return 1

    suivi = SuiviMain()
    clavier = Clavier()
    clavier.charger(FICHIER_CALIBRATION)
    synthe = Synthe()   # le signal d'une session « pincements » est la note à jouer

    # Déroulement de la session.
    if args.type == "pincements":
        hasard = random.Random()   # touches cibles tirées au hasard, différentes à chaque session
        cibles = [hasard.randrange(len(NOTES)) for _ in range(args.nombre)]
        duree_session = DUREE_PREPARATION + args.nombre * args.periode
    else:
        cibles = []
        duree_session = DUREE_PREPARATION + len(CONSIGNES_PIEGES) * args.duree_consigne

    # Fichiers de sortie.
    DOSSIER_DONNEES.mkdir(exist_ok=True)
    horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = DOSSIER_DONNEES / f"session_{horodatage}_{args.type}"
    chemin_csv = base.with_suffix(".csv")
    chemin_video = base.with_suffix(".mp4")
    fichier = open(chemin_csv, "w", newline="", encoding="utf-8")
    journal = csv.writer(fichier)
    entete = ["t", "image", "type", "consigne", "creneau", "touche_cible", "main", "mesure"]
    for i in range(NB_POINTS):
        entete += [f"x{i}", f"y{i}", f"z{i}"]
    journal.writerow(entete)
    video = None   # ouverte à la première image, quand on connaît sa taille

    print(f"Session « {args.type} », environ {duree_session:.0f} secondes.")
    if args.type == "pincements":
        print("À chaque signal (mot PINCE et note jouée), fais UN pincement sur la touche encadrée,")
        print("puis rouvre la main. Ne pince pas entre deux signaux.")
    else:
        print("Suis les consignes à l'écran. Ne fais AUCUN pincement volontaire pouce-index.")

    nb_images = nb_avec_main = 0
    nb_echecs = 0
    dernier_signal = -1
    interrompue = False
    debut = None   # la session démarre à la première image reçue

    try:
        while True:
            image = camera.lire()
            if image is None:
                nb_echecs += 1
                if nb_echecs >= ECHECS_MAX:
                    print("La caméra ne renvoie plus d'image. Arrêt.")
                    interrompue = True
                    break
                continue
            nb_echecs = 0
            if debut is None:
                debut = camera.instant_image
            t = camera.instant_image - debut
            if t >= duree_session:
                break
            hauteur, largeur = image.shape[:2]

            # --- Où en est-on dans le déroulement ? ---
            en_preparation = t < DUREE_PREPARATION
            consigne, creneau, cible = "preparation", -1, None
            if not en_preparation:
                if args.type == "pincements":
                    creneau = min(int((t - DUREE_PREPARATION) / args.periode), args.nombre - 1)
                    cible = cibles[creneau]
                    consigne = "pince"
                    if creneau != dernier_signal:
                        dernier_signal = creneau
                        synthe.jouer(cible)     # signal sonore : la note à jouer
                else:
                    creneau = min(int((t - DUREE_PREPARATION) / args.duree_consigne),
                                  len(CONSIGNES_PIEGES) - 1)
                    consigne = f"piege{creneau + 1}"

            # --- Détection et enregistrement (image brute, avant tout dessin) ---
            main_detectee = suivi.detecter(image)
            if video is None and not args.sans_video:
                video = cv2.VideoWriter(str(chemin_video), cv2.VideoWriter_fourcc(*"mp4v"), 30.0,
                                        (largeur, hauteur))
                if not video.isOpened():
                    print("Attention : impossible d'enregistrer la vidéo. La session continue sans.")
                    video = None
                    args.sans_video = True
            if video is not None:
                video.write(image)

            ligne = [f"{t:.4f}", nb_images, args.type, consigne, creneau,
                     "" if cible is None else cible]
            if main_detectee is None:
                ligne += [0, ""] + [""] * (3 * NB_POINTS)
            else:
                nb_avec_main += 1
                ligne += [1, f"{mesurer_pincement(main_detectee):.4f}"]
                for x, y, z in main_detectee.points_norm:
                    ligne += [f"{x:.5f}", f"{y:.5f}", f"{z:.5f}"]
            journal.writerow(ligne)
            nb_images += 1

            # --- Affichage des consignes ---
            if main_detectee is not None:
                dessiner_main(image, main_detectee, pouce_et_index=True)
            dessiner_clavier(image, clavier, None, touche_attendue=cible)

            restant = duree_session - t
            ecrire_a_droite(image, f"Session {args.type}", 40, echelle=0.8)
            ecrire_a_droite(image, f"reste {restant:3.0f} s", 75, echelle=0.7)
            if main_detectee is None:
                ecrire_a_droite(image, "MAIN ABSENTE", 105, ROUGE, 0.6)

            if en_preparation:
                ecrire(image, f"Prepare-toi : {DUREE_PREPARATION - t:.0f}", (15, 45), JAUNE, 1.1)
                if args.type == "pincements":
                    ecrire(image, "A chaque signal : UN pincement sur la touche encadree",
                           (15, 85), echelle=0.65)
                else:
                    ecrire(image, "Suis les consignes. AUCUN pincement volontaire.",
                           (15, 85), echelle=0.65)
            elif args.type == "pincements":
                depuis_signal = (t - DUREE_PREPARATION) - creneau * args.periode
                if depuis_signal < DUREE_SIGNAL:
                    ecrire(image, f"PINCE : {NOTES[cible]}", (15, 50), VERT, 1.3)
                else:
                    ecrire(image, "relache et attends", (15, 45), echelle=0.9)
                ecrire(image, f"pincement {creneau + 1} / {args.nombre}", (15, 85), echelle=0.65)
            else:
                depuis_consigne = (t - DUREE_PREPARATION) - creneau * args.duree_consigne
                ecrire(image, CONSIGNES_PIEGES[creneau], (15, 45), JAUNE, 0.8)
                ecrire(image, f"consigne {creneau + 1} / {len(CONSIGNES_PIEGES)}   "
                              f"encore {args.duree_consigne - depuis_consigne:.0f} s   "
                              f"(aucun pincement volontaire)", (15, 85), echelle=0.6)

            cv2.imshow(NOM_FENETRE, image)
            code = cv2.waitKey(1) & 0xFF
            if code in (ord("q"), ord("Q"), TOUCHE_ECHAP):
                interrompue = True
                break
    except KeyboardInterrupt:
        interrompue = True
    finally:
        synthe.fermer()
        suivi.fermer()
        camera.fermer()
        cv2.destroyAllWindows()
        fichier.close()
        if video is not None:
            video.release()

    # Une session interrompue est gardée, mais son nom le signale pour l'écarter de l'analyse.
    if interrompue:
        for chemin in (chemin_csv, chemin_video):
            if chemin.exists():
                chemin.rename(chemin.with_name(chemin.stem + "_interrompue" + chemin.suffix))
        chemin_csv = chemin_csv.with_name(chemin_csv.stem + "_interrompue.csv")

    # Fiche de la session : conditions d'enregistrement, pour le rapport.
    with open(DOSSIER_DONNEES / "sessions.txt", "a", encoding="utf-8") as fiche:
        fiche.write(f"{chemin_csv.name} | type {args.type} | {nb_images} images | "
                    f"main {nb_avec_main} | {'INTERROMPUE' if interrompue else 'complete'} | "
                    f"{args.note}\n")

    print()
    print("=== Bilan ===")
    print(f"Session               : {args.type}" + (" (INTERROMPUE)" if interrompue else ""))
    print(f"Images enregistrées   : {nb_images}")
    if nb_images > 0:
        print(f"Main détectée         : {nb_avec_main} images sur {nb_images} "
              f"({100.0 * nb_avec_main / nb_images:.0f} %)")
    print(f"Données               : {chemin_csv}")
    if not args.sans_video:
        print(f"Vidéo                 : {chemin_csv.with_suffix('.mp4')}")
    return 0 if nb_images > 0 and not interrompue else 1


if __name__ == "__main__":
    sys.exit(main())
