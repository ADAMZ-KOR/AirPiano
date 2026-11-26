"""Air Piano - application principale (modes libre et apprentissage).

L'index choisit une touche, un pincement pouce-index joue la note.

- Mode libre : on joue ce que l'on veut.
- Mode apprentissage : une mélodie est affichée, la prochaine note est mise
  en évidence, chaque note jouée est comparée à la note attendue.

Deux façons de décider qu'un pincement est une note :
- « seuils » : la machine à états sur la distance pouce-index (par défaut) ;
- « mixte »  : les seuils proposent, un classifieur entraîné sur des exemples
  (entrainement.py) regarde la forme de la main et peut refuser.

Lancement (environnement virtuel activé) :
    python air_piano.py
    python air_piano.py --fermeture 0.22 --ouverture 0.30   # essayer d'autres seuils
    python air_piano.py --retard 0.15                       # autre retard de sélection
    python air_piano.py --decision mixte                    # seuils + accord du classifieur
    python air_piano.py --lecture-directe                   # ancienne lecture de la caméra (secours)
    python air_piano.py --camera 1

Touches du clavier de l'ordinateur (fenêtre vidéo au premier plan) :
    m : changer de mode (libre / apprentissage)
    i : activer ou désactiver le classifieur (décision « seuils » ou « mixte »)
    1, 2, 3 : choisir une mélodie et (re)commencer l'exercice
    c : calibrer (balayer la main de gauche à droite pendant 5 secondes)
    r : revenir à la zone par défaut
    d : afficher ou masquer le squelette, le point brut et la courbe
    q ou Échap : quitter

Chaque lancement enregistre un journal dans le dossier « journaux »
(une ligne par image), utilisé pour les réglages et l'évaluation.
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

from affichage import JAUNE, ROUGE, VERT, dessiner_interface
from apprentissage import BONNE, MAUVAISE, MELODIES, Exercice
from camera import Camera, afficher_aide_camera
from caracteristiques import ExtracteurCaracteristiques
from classifieur import ClassifieurPincement
from clavier import NOTES, Clavier
from lissage import FiltrePoint
from pincement import (ETAT_ABSENTE, ETAT_ATTENTE, ETAT_PINCE, ETAT_PRET,
                       SEUIL_FERMETURE_DEFAUT, SEUIL_OUVERTURE_DEFAUT, DetecteurPincement,
                       MemoireSelection, mesurer_pincement)
from son import Synthe
from suivi_main import INDEX_BOUT, SuiviMain

NOM_FENETRE = "Air Piano"
TOUCHE_ECHAP = 27
ECHECS_MAX = 30                # lectures ratées consécutives avant d'abandonner
AFFICHAGES_SAUTES_MAX = 1      # on ne saute jamais deux affichages de suite
DUREE_CALIBRATION = 5.0        # secondes
DUREE_MESSAGE = 3.0            # secondes d'affichage d'un message
DUREE_FLASH = 0.30             # durée minimale d'affichage de la touche jouée (s)
MODE_LIBRE = "libre"
MODE_APPRENTISSAGE = "apprentissage"
# On joue la touche sélectionnée 0,1 s avant le pincement. Valeur choisie en rejouant une
# session réelle : avec 0,2 s, pincer dès l'arrivée sur une touche jouait la précédente.
RETARD_SELECTION_DEFAUT = 0.10
NB_POINTS_COURBE = 60          # longueur de la courbe affichée (en images)
DOSSIER = Path(__file__).resolve().parent
FICHIER_CALIBRATION = DOSSIER / "calibration.json"
FICHIER_MODELE = DOSSIER / "modele_pincement.json"
DOSSIER_JOURNAUX = DOSSIER / "journaux"

TEXTES_ETAT = {
    ETAT_ABSENTE: ("MAIN ABSENTE", ROUGE),
    ETAT_ATTENTE: ("OUVRE LA MAIN", JAUNE),
    ETAT_PRET: ("PRET", VERT),
    ETAT_PINCE: ("PINCEMENT DETECTE", JAUNE),
}


def lire_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Air Piano : piano virtuel contrôlé par les gestes")
    parser.add_argument("--camera", type=int, default=0, help="numéro de la caméra (0 par défaut)")
    parser.add_argument("--complexite", type=int, default=1, choices=[0, 1],
                        help="0 = modèle léger, 1 = modèle complet (par défaut)")
    parser.add_argument("--fermeture", type=float, default=SEUIL_FERMETURE_DEFAUT,
                        help=f"seuil de fermeture (par défaut {SEUIL_FERMETURE_DEFAUT})")
    parser.add_argument("--ouverture", type=float, default=SEUIL_OUVERTURE_DEFAUT,
                        help=f"seuil d'ouverture (par défaut {SEUIL_OUVERTURE_DEFAUT})")
    parser.add_argument("--images-fermeture", type=int, default=1,
                        help="images consécutives exigées pour valider un pincement (par défaut 1)")
    parser.add_argument("--retard", type=float, default=RETARD_SELECTION_DEFAUT,
                        help=f"retard de sélection en secondes (par défaut {RETARD_SELECTION_DEFAUT})")
    parser.add_argument("--ips", type=int, default=None,
                        help="cadence demandée à la caméra, par exemple 30 (essai, peut être ignoré)")
    parser.add_argument("--lecture-directe", action="store_true",
                        help="lire la caméra sans fil d'exécution séparé (secours)")
    parser.add_argument("--decision", choices=["seuils", "mixte"], default="seuils",
                        help="seuils seuls (par défaut) ou seuils + accord du classifieur")
    parser.add_argument("--seuil-ia", type=float, default=None,
                        help="probabilité minimale pour que le classifieur accepte (par défaut : "
                             "celle du modèle)")
    parser.add_argument("--volume", type=float, default=0.5, help="volume de 0 à 1 (par défaut 0.5)")
    parser.add_argument("--sans-journal", action="store_true", help="ne pas enregistrer de journal")
    return parser.parse_args()


def main() -> int:
    args = lire_arguments()
    if not args.fermeture < args.ouverture:
        print("Le seuil de fermeture doit être inférieur au seuil d'ouverture.")
        return 1

    camera = Camera(numero=args.camera, ips=args.ips, fil_separe=not args.lecture_directe)
    if not camera.est_ouverte():
        afficher_aide_camera(args.camera, "air_piano.py")
        return 1

    suivi = SuiviMain(complexite=args.complexite)
    filtre = FiltrePoint()
    clavier = Clavier()
    clavier.charger(FICHIER_CALIBRATION)
    detecteur = DetecteurPincement(args.fermeture, args.ouverture,
                                   images_fermeture=args.images_fermeture)
    memoire = MemoireSelection()

    # Couche décisionnelle par apprentissage (facultative).
    extracteur = ExtracteurCaracteristiques()
    classifieur = ClassifieurPincement.charger(FICHIER_MODELE)
    if classifieur is not None and args.seuil_ia is not None:
        classifieur.seuil = args.seuil_ia
    decision_mixte = args.decision == "mixte"
    if decision_mixte and classifieur is None:
        print("Aucun modèle utilisable (modele_pincement.json) : lance d'abord entrainement.py. "
              "Décision par seuils seuls.")
        decision_mixte = False
    nb_refus_ia = 0
    pincement_refuse = False       # le pincement en cours a-t-il été refusé par le classifieur ?

    synthe = Synthe(volume=min(max(args.volume, 0.0), 1.0))  # les notes sont préparées ici

    # Journal : une ligne par image.
    fichier_journal = journal = None
    chemin_journal = None
    if not args.sans_journal:
        DOSSIER_JOURNAUX.mkdir(exist_ok=True)
        chemin_journal = DOSSIER_JOURNAUX / f"air_piano_{datetime.now():%Y%m%d_%H%M%S}.csv"
        fichier_journal = open(chemin_journal, "w", newline="", encoding="utf-8")
        journal = csv.writer(fichier_journal)
        journal.writerow(["t", "main", "mesure", "etat", "touche", "x_brut", "x_lisse", "y_lisse",
                          "declenchement", "touche_jouee", "delai_interne_ms",
                          "attente_camera_ms", "traitement_ms", "age_image_ms",
                          "detection_ms", "dessin_ms", "affichage_ms",
                          "mode", "melodie", "attendue", "resultat",
                          "decision", "p_ia", "refus_ia"])

    afficher_details = True
    fin_calibration = None
    positions_calibration = []
    message, fin_message = "", 0.0
    touche_jouee = None            # dernière touche déclenchée
    fin_flash = 0.0
    mode = MODE_LIBRE
    exercice = None                # exercice en cours (mode apprentissage)
    derniere_note_fausse = False   # la dernière note jouée était-elle une erreur ?
    exercices_termines = []        # résumés des exercices terminés
    courbe = deque(maxlen=NB_POINTS_COURBE)

    # Compteurs pour le bilan final.
    nb_images = nb_avec_main = nb_affichages = 0
    affichages_sautes = 0
    duree_affichage_estimee = 0.025   # secondes ; corrigée en continu par la mesure
    mesures = []                   # toutes les mesures (main présente)
    notes_jouees = []              # noms des notes déclenchées
    delais_internes = []           # ms entre l'arrivée de l'image et l'ordre de jouer
    attentes_camera = []           # ms passées à attendre l'image suivante
    traitements = []               # ms de travail par image (détection, dessin, affichage)
    ages_image = []                # ms entre l'arrivée de l'image et le début de son traitement
    durees_detection, durees_dessin, durees_affichage = [], [], []

    nb_echecs = 0
    ips_lissees = 0.0
    debut = time.perf_counter()
    instant_precedent = debut
    largeur = hauteur = 0

    print("Vise une touche avec l'index, puis pince pouce et index pour la jouer.")
    print("m : mode, 1-3 : mélodie, i : classifieur, c : calibrer, r : zone par défaut, "
          "d : détails, q : quitter.")

    try:
        while True:
            avant_lecture = time.perf_counter()
            image = camera.lire()
            if image is None:
                nb_echecs += 1
                if nb_echecs >= ECHECS_MAX:
                    print("La caméra ne renvoie plus d'image. Arrêt.")
                    break
                continue
            nb_echecs = 0
            nb_images += 1
            debut_traitement = time.perf_counter()
            # Instant de référence : l'arrivée de l'image, pas le début de son traitement.
            instant = camera.instant_image
            attente_camera = (debut_traitement - avant_lecture) * 1000.0
            age_image = (debut_traitement - instant) * 1000.0
            hauteur, largeur = image.shape[:2]
            en_calibration = fin_calibration is not None

            # --- 1. Détection de la main ---
            main_detectee = suivi.detecter(image)
            fin_detection = time.perf_counter()
            duree_ms = (fin_detection - debut_traitement) * 1000.0

            # --- 2. Mesure du pincement et décision ---
            if main_detectee is None:
                mesure = None
                filtre.reinitialiser()
                memoire.vider()
                extracteur.reinitialiser()
                caracteristiques = None
                index_brut = index = None
            else:
                nb_avec_main += 1
                mesure = mesurer_pincement(main_detectee)
                mesures.append(mesure)
                # Calculées à chaque image : elles ont besoin de l'historique récent.
                caracteristiques = extracteur.calculer(main_detectee.points_norm, instant)
                index_brut = main_detectee.points[INDEX_BOUT]
                index = filtre.filtrer(index_brut, instant)
            courbe.append(mesure)

            # Pendant la calibration, on ne joue rien.
            declenchement = detecteur.mettre_a_jour(mesure, instant) and not en_calibration

            # Décision mixte : les seuils proposent, le classifieur peut refuser.
            # Le temps reste géré par la machine à états : un pincement refusé doit
            # quand même être relâché avant qu'un autre puisse être joué.
            p_ia = None
            refus_ia = False
            if detecteur.etat != ETAT_PINCE:
                pincement_refuse = False
            if declenchement and classifieur is not None and caracteristiques is not None:
                p_ia = classifieur.probabilite(caracteristiques)
                if decision_mixte and p_ia <= classifieur.seuil:
                    refus_ia = pincement_refuse = True
                    declenchement = False
                    nb_refus_ia += 1
                    print(f"  refus du classifieur (t = {instant - debut:6.2f} s, "
                          f"mesure = {mesure:.2f}, probabilité = {p_ia:.2f})")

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

            # --- 4. Note : choix de la touche et lecture du son ---
            delai_interne = None
            note_declenchee = False
            # Note attendue AVANT que la note jouée ne fasse avancer la mélodie (pour le journal).
            en_exercice = mode == MODE_APPRENTISSAGE and exercice is not None
            attendue = exercice.note_attendue() if en_exercice else None
            resultat = ""
            if declenchement:
                # Touche visée juste avant le geste ; à défaut, la touche actuelle.
                touche_jouee = memoire.touche_a(instant - args.retard)
                if touche_jouee is None:
                    touche_jouee = touche
                if touche_jouee is not None:
                    synthe.jouer(touche_jouee)   # retourne immédiatement
                    delai_interne = (time.perf_counter() - instant) * 1000.0
                    delais_internes.append(delai_interne)
                    note_declenchee = True
                    fin_flash = instant + DUREE_FLASH
                    notes_jouees.append(NOTES[touche_jouee])

                    # Mode apprentissage : comparaison avec la note attendue.
                    derniere_note_fausse = False
                    if en_exercice and not exercice.terminee:
                        resultat = exercice.jouer(touche_jouee, instant)
                        derniere_note_fausse = resultat == MAUVAISE
                    commentaire = ""
                    if resultat == BONNE:
                        commentaire = "  bonne note"
                    elif resultat == MAUVAISE:
                        commentaire = f"  ERREUR, attendu {NOTES[attendue]}"
                    print(f"  note {len(notes_jouees):3d} : {NOTES[touche_jouee]:<3} "
                          f"(t = {instant - debut:6.2f} s, mesure = {mesure:.2f}){commentaire}")
                    if resultat == BONNE and exercice.terminee:
                        exercices_termines.append(exercice.resume(instant))
                        print(f"  >> Terminé - {exercices_termines[-1]}")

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

            # --- 6. Cadence ---
            duree_image = instant - instant_precedent
            instant_precedent = instant
            if duree_image > 0:
                ips = 1.0 / duree_image
                ips_lissees = ips if ips_lissees == 0 else 0.9 * ips_lissees + 0.1 * ips

            # --- 7. Affichage ---
            # La note est déjà partie : l'affichage passe après. S'il ne reste pas
            # assez de temps pour redessiner avant l'arrivée de l'image suivante, on
            # saute ce dessin (jamais deux fois de suite). Ainsi la détection voit
            # toutes les images de la caméra, sans les faire attendre.
            afficher = (affichages_sautes >= AFFICHAGES_SAUTES_MAX
                        or duree_affichage_estimee < camera.temps_avant_prochaine_image())
            code = 255          # « aucune touche »
            dessin = affichage = 0.0
            if afficher:
                affichages_sautes = 0
                nb_affichages += 1
                debut_dessin = time.perf_counter()
                touche_verte = touche_rouge = None
                if touche_jouee is not None and (detecteur.etat == ETAT_PINCE or instant < fin_flash):
                    if derniere_note_fausse:
                        touche_rouge = touche_jouee
                    else:
                        touche_verte = touche_jouee
                en_exercice = mode == MODE_APPRENTISSAGE and exercice is not None

                texte_etat, couleur_etat = TEXTES_ETAT[detecteur.etat]
                if pincement_refuse and detecteur.etat == ETAT_PINCE:
                    texte_etat, couleur_etat = "REFUSE PAR LE CLASSIFIEUR", ROUGE

                # Tout le dessin est dans affichage.py : ici, on ne fait que transmettre l'état.
                dessiner_interface(
                    image, clavier=clavier, main=main_detectee, index=index, index_brut=index_brut,
                    mesure=mesure, texte_etat=texte_etat, couleur_etat=couleur_etat,
                    touche=touche, touche_verte=touche_verte, touche_rouge=touche_rouge,
                    exercice=exercice if en_exercice else None, instant=instant,
                    en_calibration=en_calibration,
                    restant_calibration=max(0.0, fin_calibration - instant) if en_calibration else 0.0,
                    message=message if instant < fin_message else "",
                    main_absente=main_detectee is None, mode=mode, son_actif=synthe.actif,
                    decision_mixte=decision_mixte, details=afficher_details, courbe=courbe,
                    seuil_fermeture=detecteur.seuil_fermeture,
                    seuil_ouverture=detecteur.seuil_ouverture,
                    ips=ips_lissees, duree_detection_ms=duree_ms)
                fin_dessin = time.perf_counter()
                cv2.imshow(NOM_FENETRE, image)
                code = cv2.waitKey(1) & 0xFF
                fin_affichage = time.perf_counter()
                dessin = (fin_dessin - debut_dessin) * 1000.0
                affichage = (fin_affichage - fin_dessin) * 1000.0
                durees_dessin.append(dessin)
                durees_affichage.append(affichage)
                duree_affichage_estimee = (0.9 * duree_affichage_estimee
                                           + 0.1 * (fin_affichage - debut_dessin))
            else:
                affichages_sautes += 1

            traitement = (time.perf_counter() - debut_traitement) * 1000.0
            attentes_camera.append(attente_camera)
            traitements.append(traitement)
            ages_image.append(age_image)
            durees_detection.append(duree_ms)

            # --- 8. Journal (une ligne par image) ---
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
                    1 if note_declenchee else 0,
                    touche_jouee if note_declenchee else "",
                    "" if delai_interne is None else f"{delai_interne:.1f}",
                    f"{attente_camera:.1f}",
                    f"{traitement:.1f}",
                    f"{age_image:.1f}",
                    f"{duree_ms:.1f}",
                    f"{dessin:.1f}" if afficher else "",
                    f"{affichage:.1f}" if afficher else "",
                    mode,
                    exercice.numero + 1 if exercice is not None and mode == MODE_APPRENTISSAGE else "",
                    "" if attendue is None else attendue,
                    resultat,
                    "mixte" if decision_mixte else "seuils",
                    "" if p_ia is None else f"{p_ia:.3f}",
                    1 if refus_ia else 0,
                ])

            # --- 9. Clavier de l'ordinateur ---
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
            elif code in (ord("i"), ord("I")):
                if classifieur is None:
                    message = "Pas de modele : lance entrainement.py"
                else:
                    decision_mixte = not decision_mixte
                    message = "Classifieur active" if decision_mixte else "Classifieur desactive"
                fin_message = time.perf_counter() + DUREE_MESSAGE
            elif code in (ord("m"), ord("M")):
                if mode == MODE_LIBRE:
                    mode = MODE_APPRENTISSAGE
                    if exercice is None:
                        exercice = Exercice(0)
                else:
                    mode = MODE_LIBRE
                derniere_note_fausse = False
            elif code in (ord("1"), ord("2"), ord("3")):
                numero_melodie = code - ord("1")
                if numero_melodie < len(MELODIES):
                    mode = MODE_APPRENTISSAGE
                    exercice = Exercice(numero_melodie)   # (re)commence la mélodie choisie
                    derniere_note_fausse = False
            if (afficher and nb_affichages > 5
                    and cv2.getWindowProperty(NOM_FENETRE, cv2.WND_PROP_VISIBLE) < 1):
                break
    except KeyboardInterrupt:
        pass  # Ctrl+C dans le Terminal : on sort proprement.
    finally:
        latence_audio = synthe.latence_ms
        synthe.fermer()
        suivi.fermer()
        camera.fermer()
        cv2.destroyAllWindows()
        if fichier_journal is not None:
            fichier_journal.close()

    duree = time.perf_counter() - debut
    print()
    print("=== Bilan ===")
    print(f"Seuils                : fermeture {detecteur.seuil_fermeture:.2f}, "
          f"ouverture {detecteur.seuil_ouverture:.2f} "
          f"(confirmée {detecteur.duree_ouverture * 1000:.0f} ms, ou franche au-dessus de "
          f"{detecteur.seuil_ouverture_franche:.2f})")
    print(f"Retard de sélection   : {args.retard:.2f} s")
    print(f"Zone du clavier       : de {clavier.gauche:.2f} à {clavier.droite:.2f} de la largeur")
    print(f"Images traitées       : {nb_images} en {duree:.1f} s")
    if nb_images > 0 and duree > 0:
        print(f"Cadence moyenne       : {nb_images / duree:.1f} images/s")
        print(f"Main détectée         : {nb_avec_main} images sur {nb_images} "
              f"({100.0 * nb_avec_main / nb_images:.0f} %)")
    print(f"Décision en fin de session : {'seuils + classifieur' if decision_mixte else 'seuils seuls'}")
    print(f"Notes déclenchées     : {len(notes_jouees)}")
    if classifieur is not None:
        print(f"Refus du classifieur  : {nb_refus_ia} (seuil de probabilité {classifieur.seuil:.2f})")
    if notes_jouees:
        print(f"Suite jouée           : {' '.join(notes_jouees)}")
    if exercices_termines:
        print("Exercices terminés    :")
        for resume in exercices_termines:
            print(f"  - {resume}")
    if mesures:
        c5, c50, c95 = np.percentile(mesures, [5, 50, 95])
        print(f"Mesure de pincement   : centiles 5/50/95 = {c5:.2f} / {c50:.2f} / {c95:.2f}")
    if delais_internes:
        print(f"Délai image -> ordre de jouer : médiane {np.median(delais_internes):.1f} ms, "
              f"maximum {max(delais_internes):.1f} ms")
    if traitements:
        print(f"Lecture de la caméra  : {'fil séparé' if camera.fil_separe else 'directe'}")
        print(f"Attente de la caméra  : médiane {np.median(attentes_camera):.1f} ms par image")
        print(f"Âge de l'image au début du traitement : médiane {np.median(ages_image):.1f} ms")
        print(f"Traitement par image  : médiane {np.median(traitements):.1f} ms")
        print(f"  détection           : médiane {np.median(durees_detection):.1f} ms")
        if durees_dessin:
            print(f"  dessin              : médiane {np.median(durees_dessin):.1f} ms (images affichées)")
            print(f"  affichage à l'écran : médiane {np.median(durees_affichage):.1f} ms (images affichées)")
        print(f"Images affichées      : {nb_affichages} sur {nb_images}")
    if latence_audio is not None:
        print(f"Latence audio annoncée par le système : {latence_audio:.0f} ms")
    if chemin_journal is not None:
        print(f"Journal enregistré    : {chemin_journal}")
    return 0 if nb_images > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
