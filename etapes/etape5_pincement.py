"""Air Piano - Étape 5 : reconnaissance du pincement.

Objectif : déclencher exactement un événement « note » par pincement
pouce-index, sur la touche visée juste avant le geste. Aucun son à cette
étape : la touche jouée passe au vert et s'affiche dans le Terminal.

Lancement (environnement virtuel activé) :
    python etapes/etape5_pincement.py
    python etapes/etape5_pincement.py --fermeture 0.22 --ouverture 0.38   # essayer d'autres seuils
    python etapes/etape5_pincement.py --camera 1

Touches du clavier de l'ordinateur (fenêtre vidéo au premier plan) :
    c : calibrer (balayer la main de gauche à droite pendant 5 secondes)
    r : revenir à la zone par défaut
    d : afficher ou masquer le squelette, le point brut et la courbe
    q ou Échap : quitter

Chaque lancement enregistre un journal dans le dossier « journaux »
(une ligne par image) : il sert à régler les seuils sur des mesures réelles.
"""

import argparse
import csv
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# Ce script est rangé dans etapes/ : les modules du projet sont dans le dossier parent.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from affichage import (JAUNE, ROUGE, VERT, dessiner_clavier, dessiner_courbe, dessiner_curseur,
                       dessiner_main, ecrire, ecrire_a_droite)
from camera import Camera, afficher_aide_camera
from clavier import NOTES, Clavier
from lissage import FiltrePoint
from pincement import (ETAT_ABSENTE, ETAT_ATTENTE, ETAT_PINCE, ETAT_PRET,
                       SEUIL_FERMETURE_DEFAUT, SEUIL_OUVERTURE_DEFAUT, DetecteurPincement,
                       MemoireSelection, mesurer_pincement)
from suivi_main import INDEX_BOUT, SuiviMain

NOM_FENETRE = "Air Piano - etape 5 : pincement"
TOUCHE_ECHAP = 27
ECHECS_MAX = 30                # lectures ratées consécutives avant d'abandonner
DUREE_CALIBRATION = 5.0        # secondes
DUREE_MESSAGE = 3.0            # secondes d'affichage d'un message
DUREE_FLASH = 0.30             # durée minimale d'affichage de la touche jouée (s)
RETARD_SELECTION = 0.20        # on joue la touche sélectionnée 0,2 s avant le pincement
NB_POINTS_COURBE = 60          # longueur de la courbe affichée (en images)
DOSSIER = Path(__file__).resolve().parent.parent
FICHIER_CALIBRATION = DOSSIER / "calibration.json"
DOSSIER_JOURNAUX = DOSSIER / "journaux"

TEXTES_ETAT = {
    ETAT_ABSENTE: ("MAIN ABSENTE", ROUGE),
    ETAT_ATTENTE: ("OUVRE LA MAIN", JAUNE),
    ETAT_PRET: ("PRET", VERT),
    ETAT_PINCE: ("PINCEMENT DETECTE", JAUNE),
}


def lire_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reconnaissance du pincement pour Air Piano")
    parser.add_argument("--camera", type=int, default=0, help="numéro de la caméra (0 par défaut)")
    parser.add_argument("--complexite", type=int, default=1, choices=[0, 1],
                        help="0 = modèle léger, 1 = modèle complet (par défaut)")
    parser.add_argument("--fermeture", type=float, default=SEUIL_FERMETURE_DEFAUT,
                        help=f"seuil de fermeture (par défaut {SEUIL_FERMETURE_DEFAUT})")
    parser.add_argument("--ouverture", type=float, default=SEUIL_OUVERTURE_DEFAUT,
                        help=f"seuil d'ouverture (par défaut {SEUIL_OUVERTURE_DEFAUT})")
    parser.add_argument("--images-fermeture", type=int, default=1,
                        help="images consécutives exigées pour valider un pincement (par défaut 1)")
    parser.add_argument("--sans-journal", action="store_true", help="ne pas enregistrer de journal")
    return parser.parse_args()


def main() -> int:
    args = lire_arguments()
    if not args.fermeture < args.ouverture:
        print("Le seuil de fermeture doit être inférieur au seuil d'ouverture.")
        return 1

    camera = Camera(numero=args.camera)
    if not camera.est_ouverte():
        afficher_aide_camera(args.camera, "etape5_pincement.py")
        return 1

    suivi = SuiviMain(complexite=args.complexite)
    filtre = FiltrePoint()
    clavier = Clavier()
    clavier.charger(FICHIER_CALIBRATION)
    detecteur = DetecteurPincement(args.fermeture, args.ouverture,
                                   images_fermeture=args.images_fermeture)
    memoire = MemoireSelection()

    # Journal : une ligne par image.
    fichier_journal = journal = None
    chemin_journal = None
    if not args.sans_journal:
        DOSSIER_JOURNAUX.mkdir(exist_ok=True)
        chemin_journal = DOSSIER_JOURNAUX / f"etape5_{datetime.now():%Y%m%d_%H%M%S}.csv"
        fichier_journal = open(chemin_journal, "w", newline="", encoding="utf-8")
        journal = csv.writer(fichier_journal)
        journal.writerow(["t", "main", "mesure", "etat", "touche", "x_brut", "x_lisse", "y_lisse",
                          "declenchement", "touche_jouee"])

    afficher_details = True
    fin_calibration = None
    positions_calibration = []
    message, fin_message = "", 0.0
    touche_jouee = None            # dernière touche déclenchée
    fin_flash = 0.0
    courbe = deque(maxlen=NB_POINTS_COURBE)

    # Compteurs pour le bilan final.
    nb_images = nb_avec_main = 0
    mesures = []                   # toutes les mesures (main présente)
    notes_jouees = []              # noms des notes déclenchées
    minimums_pincements = []       # mesure la plus basse atteinte pendant chaque pincement
    minimum_en_cours = None

    nb_echecs = 0
    ips_lissees = 0.0
    debut = time.perf_counter()
    instant_precedent = debut
    largeur = hauteur = 0

    print("Vise une touche avec l'index, puis pince pouce et index pour la jouer.")
    print("c : calibrer, r : zone par défaut, d : détails, q : quitter.")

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
            instant = time.perf_counter()
            hauteur, largeur = image.shape[:2]
            en_calibration = fin_calibration is not None

            # --- 1. Détection de la main ---
            main_detectee = suivi.detecter(image)
            duree_ms = (time.perf_counter() - instant) * 1000.0

            # --- 2. Mesure du pincement et décision ---
            if main_detectee is None:
                mesure = None
                filtre.reinitialiser()
                memoire.vider()
                index_brut = index = None
            else:
                nb_avec_main += 1
                mesure = mesurer_pincement(main_detectee)
                mesures.append(mesure)
                index_brut = main_detectee.points[INDEX_BOUT]
                index = filtre.filtrer(index_brut, instant)
            courbe.append(mesure)

            # Pendant la calibration, on ne joue rien.
            declenchement = detecteur.mettre_a_jour(mesure, instant) and not en_calibration

            # --- 3. Sélection de la touche ---
            # Pendant un pincement, la sélection est figée : l'index bouge à cause
            # du geste lui-même, pas parce que l'utilisateur change de touche.
            if index is None:
                touche = clavier.mettre_a_jour(None)
            elif detecteur.etat == ETAT_PINCE:
                touche = clavier.touche
            else:
                touche = clavier.mettre_a_jour(float(index[0]) / largeur)
                memoire.ajouter(instant, touche)

            # --- 4. Événement « note » ---
            if declenchement:
                # Touche visée juste avant le geste ; à défaut, la touche actuelle.
                touche_jouee = memoire.touche_a(instant - RETARD_SELECTION)
                if touche_jouee is None:
                    touche_jouee = touche
                if touche_jouee is not None:
                    fin_flash = instant + DUREE_FLASH
                    notes_jouees.append(NOTES[touche_jouee])
                    print(f"  note {len(notes_jouees):3d} : {NOTES[touche_jouee]:<3} "
                          f"(t = {instant - debut:6.2f} s, mesure = {mesure:.2f})")

            # Suivi du minimum atteint pendant chaque pincement (pour régler les seuils).
            if detecteur.etat == ETAT_PINCE and mesure is not None:
                minimum_en_cours = mesure if minimum_en_cours is None else min(minimum_en_cours, mesure)
            elif minimum_en_cours is not None:
                minimums_pincements.append(minimum_en_cours)
                minimum_en_cours = None

            # --- 5. Calibration en cours ---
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
                    memoire.vider()

            # --- 6. Journal ---
            if journal is not None:
                journal.writerow([
                    f"{instant - debut:.4f}",
                    0 if main_detectee is None else 1,
                    "" if mesure is None else f"{mesure:.4f}",
                    detecteur.etat,
                    "" if touche is None else touche,
                    "" if index_brut is None else f"{float(index_brut[0]):.1f}",
                    "" if index is None else f"{float(index[0]):.1f}",
                    "" if index is None else f"{float(index[1]):.1f}",
                    1 if declenchement else 0,
                    touche_jouee if declenchement and touche_jouee is not None else "",
                ])

            # --- 7. Cadence ---
            duree_image = instant - instant_precedent
            instant_precedent = instant
            if duree_image > 0:
                ips = 1.0 / duree_image
                ips_lissees = ips if ips_lissees == 0 else 0.9 * ips_lissees + 0.1 * ips

            # --- 8. Affichage ---
            touche_verte = None
            if touche_jouee is not None and (detecteur.etat == ETAT_PINCE or instant < fin_flash):
                touche_verte = touche_jouee

            if main_detectee is not None and afficher_details:
                dessiner_main(image, main_detectee, pouce_et_index=True)
            dessiner_clavier(image, clavier, None if en_calibration else touche,
                             touche_jouee=None if en_calibration else touche_verte,
                             attenue=en_calibration)
            if index is not None:
                dessiner_curseur(image, index, index_brut if afficher_details else None)

            texte_etat, couleur_etat = TEXTES_ETAT[detecteur.etat]
            ecrire(image, texte_etat, (15, 40), couleur_etat, 1.0)

            if en_calibration:
                restant = max(0.0, fin_calibration - instant)
                ecrire(image, f"CALIBRATION : balaye de gauche a droite ({restant:.0f} s)",
                       (15, 80), JAUNE, 0.8)
            elif instant < fin_message:
                ecrire(image, message, (15, 80), JAUNE, 0.8)
            else:
                ecrire(image, "c calibrer   r zone par defaut   d details   q quitter",
                       (15, 75), echelle=0.55)

            if afficher_details:
                dessiner_courbe(image, courbe, detecteur.seuil_fermeture, detecteur.seuil_ouverture)
                texte_mesure = "-" if mesure is None else f"{mesure:.2f}"
                ecrire(image, f"pincement {texte_mesure}", (15, 208), echelle=0.55)

            nom = NOTES[touche] if touche is not None and not en_calibration else "-"
            ecrire_a_droite(image, f"Touche : {nom}", 40, echelle=1.0)
            ecrire_a_droite(image, f"Notes jouees : {len(notes_jouees)}", 75, echelle=0.7)
            ecrire_a_droite(image, f"{ips_lissees:4.1f} images/s  {duree_ms:4.1f} ms", 105,
                            echelle=0.55)
            cv2.imshow(NOM_FENETRE, image)

            # --- 9. Clavier de l'ordinateur ---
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
                memoire.vider()
                message, fin_message = "Zone par defaut", time.perf_counter() + DUREE_MESSAGE
            elif code in (ord("d"), ord("D")):
                afficher_details = not afficher_details
            if nb_images > 5 and cv2.getWindowProperty(NOM_FENETRE, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass  # Ctrl+C dans le Terminal : on sort proprement.
    finally:
        suivi.fermer()
        camera.fermer()
        cv2.destroyAllWindows()
        if fichier_journal is not None:
            fichier_journal.close()

    if minimum_en_cours is not None:
        minimums_pincements.append(minimum_en_cours)

    duree = time.perf_counter() - debut
    print()
    print("=== Bilan ===")
    print(f"Seuils                : fermeture {detecteur.seuil_fermeture:.2f}, "
          f"ouverture {detecteur.seuil_ouverture:.2f}, "
          f"validation sur {detecteur.images_fermeture} image(s)")
    print(f"Zone du clavier       : de {clavier.gauche:.2f} à {clavier.droite:.2f} de la largeur")
    print(f"Images traitées       : {nb_images} en {duree:.1f} s")
    if nb_images > 0 and duree > 0:
        print(f"Cadence moyenne       : {nb_images / duree:.1f} images/s")
        print(f"Main détectée         : {nb_avec_main} images sur {nb_images} "
              f"({100.0 * nb_avec_main / nb_images:.0f} %)")
    print(f"Notes déclenchées     : {len(notes_jouees)}")
    if notes_jouees:
        print(f"Suite jouée           : {' '.join(notes_jouees)}")
    if mesures:
        c5, c25, c50, c75, c95 = np.percentile(mesures, [5, 25, 50, 75, 95])
        print(f"Mesure de pincement   : centiles 5/25/50/75/95 = "
              f"{c5:.2f} / {c25:.2f} / {c50:.2f} / {c75:.2f} / {c95:.2f}")
    if minimums_pincements:
        print(f"Minimum par pincement : médiane {np.median(minimums_pincements):.2f}, "
              f"le moins serré {max(minimums_pincements):.2f}")
    if chemin_journal is not None:
        print(f"Journal enregistré    : {chemin_journal}")
    return 0 if nb_images > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
