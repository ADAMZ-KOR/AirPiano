"""Air Piano - fonctions de dessin partagées par tous les scripts.

Rappel : OpenCV range les couleurs dans l'ordre (bleu, vert, rouge).

Organisation de l'écran de air_piano.py (voir dessiner_interface) :
- un bandeau sombre en haut : état du pincement, touche visée, aide, mode ;
- à gauche sous le bandeau : la mélodie (mode apprentissage), puis la courbe
  de pincement et les mesures (si les détails sont affichés) ;
- au centre : les messages (calibration, main absente) ;
- en bas : le clavier, et au-dessus la note qui vient d'être jouée.
Les textes sont posés sur des fonds sombres semi-transparents : ils restent
lisibles quel que soit l'arrière-plan, et la main ne passe plus « dans » le texte.
"""

from typing import Optional

import cv2
import numpy as np

from clavier import NOTES, Clavier
from suivi_main import CONNEXIONS, INDEX_BOUT, POUCE_BOUT, Main

BLANC = (255, 255, 255)
NOIR = (0, 0, 0)
VERT = (80, 220, 80)
ROUGE = (60, 60, 235)
JAUNE = (0, 220, 255)
ORANGE = (0, 150, 255)
BLEU = (255, 160, 40)
GRIS = (200, 200, 200)

POLICE = cv2.FONT_HERSHEY_SIMPLEX

# Le clavier est dessiné dans une bande en bas de l'image.
HAUT_CLAVIER = 0.72   # fraction de la hauteur de l'image
BAS_CLAVIER = 0.98

HAUTEUR_BANDEAU = 74   # pixels, bandeau d'information en haut de l'image
MARGE = 12             # pixels, marge gauche et droite des textes


# ------------------------------------------------------------------ textes

def ecrire(image: np.ndarray, texte: str, position: tuple, couleur: tuple = BLANC,
           echelle: float = 0.7) -> None:
    """Écrit un texte lisible sur n'importe quel fond (contour noir).

    Les polices d'OpenCV ne connaissent pas les accents : texte en ASCII.
    """
    cv2.putText(image, texte, position, POLICE, echelle, NOIR, 4, cv2.LINE_AA)
    cv2.putText(image, texte, position, POLICE, echelle, couleur, 2, cv2.LINE_AA)


def ecrire_fin(image: np.ndarray, texte: str, position: tuple, couleur: tuple = GRIS,
               echelle: float = 0.45) -> None:
    """Petit texte sans contour, pour les zones déjà posées sur un fond sombre."""
    cv2.putText(image, texte, position, POLICE, echelle, couleur, 1, cv2.LINE_AA)


def taille_texte(texte: str, echelle: float) -> tuple:
    """Largeur et hauteur (en pixels) d'un texte écrit avec ecrire()."""
    (largeur, hauteur), _ = cv2.getTextSize(texte, POLICE, echelle, 2)
    return largeur, hauteur


def ecrire_a_droite(image: np.ndarray, texte: str, y: int, couleur: tuple = BLANC,
                    echelle: float = 0.7) -> None:
    """Comme ecrire(), mais aligné sur le bord droit de l'image."""
    largeur_texte, _ = taille_texte(texte, echelle)
    ecrire(image, texte, (image.shape[1] - largeur_texte - 15, y), couleur, echelle)


def _point(p) -> tuple:
    return int(round(float(p[0]))), int(round(float(p[1])))


# ------------------------------------------------------- fonds et étiquettes

def _teinter(zone: np.ndarray, couleur: tuple, opacite: float) -> None:
    """Mélange une couleur unie avec une zone de l'image (effet de transparence)."""
    if zone.size == 0:
        return
    calque = np.empty_like(zone)
    calque[:] = couleur
    cv2.addWeighted(calque, opacite, zone, 1.0 - opacite, 0.0, dst=zone)


def dessiner_panneau(image: np.ndarray, x0: int, y0: int, x1: int, y1: int,
                     opacite: float = 0.55, bord: Optional[tuple] = None) -> None:
    """Fond sombre semi-transparent, limité aux bords de l'image."""
    hauteur, largeur = image.shape[:2]
    x0, x1 = max(0, x0), min(largeur, x1)
    y0, y1 = max(0, y0), min(hauteur, y1)
    if x1 <= x0 or y1 <= y0:
        return
    _teinter(image[y0:y1, x0:x1], NOIR, opacite)
    if bord is not None:
        cv2.rectangle(image, (x0, y0), (x1 - 1, y1 - 1), bord, 1)


def dessiner_badge(image: np.ndarray, texte: str, coin: tuple, couleur: tuple,
                   echelle: float = 0.75, couleur_texte: Optional[tuple] = None) -> tuple:
    """Étiquette pleine (fond de couleur, texte contrasté). coin = (x, y) en haut à gauche.

    Renvoie le coin opposé (x, y) en bas à droite, pour placer la suite.
    """
    largeur_texte, hauteur_texte = taille_texte(texte, echelle)
    marge = max(6, int(10 * echelle))
    x0, y0 = coin
    x1, y1 = x0 + largeur_texte + 2 * marge, y0 + hauteur_texte + 2 * marge
    cv2.rectangle(image, (x0, y0), (x1, y1), couleur, -1)
    if couleur_texte is None:
        couleur_texte = BLANC if couleur == ROUGE else NOIR
    cv2.putText(image, texte, (x0 + marge, y1 - marge), POLICE, echelle, couleur_texte, 2,
                cv2.LINE_AA)
    return x1, y1


def ecrire_centre(image: np.ndarray, texte: str, y: int, couleur: tuple = BLANC,
                  echelle: float = 0.8) -> None:
    """Texte centré horizontalement sur un fond sombre. y = ligne de base du texte."""
    largeur_texte, hauteur_texte = taille_texte(texte, echelle)
    x = (image.shape[1] - largeur_texte) // 2
    dessiner_panneau(image, x - 14, y - hauteur_texte - 12, x + largeur_texte + 14, y + 14, 0.65)
    ecrire(image, texte, (x, y), couleur, echelle)


# -------------------------------------------------------------------- main

def dessiner_main(image: np.ndarray, main: Main, pouce_et_index: bool = True) -> None:
    """Dessine le squelette de la main, et si demandé met en valeur le pouce et l'index."""
    points = [_point(p) for p in main.points]

    for debut, fin in CONNEXIONS:
        cv2.line(image, points[debut], points[fin], GRIS, 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(image, point, 4, BLEU, -1, cv2.LINE_AA)

    if pouce_et_index:
        cv2.circle(image, points[POUCE_BOUT], 9, JAUNE, -1, cv2.LINE_AA)
        cv2.circle(image, points[POUCE_BOUT], 9, NOIR, 2, cv2.LINE_AA)
        cv2.circle(image, points[INDEX_BOUT], 11, VERT, -1, cv2.LINE_AA)
        cv2.circle(image, points[INDEX_BOUT], 11, NOIR, 2, cv2.LINE_AA)


def dessiner_lien_pincement(image: np.ndarray, main: Main, mesure: Optional[float],
                            seuil_fermeture: float, seuil_ouverture: float) -> None:
    """Trait entre le bout du pouce et le bout de l'index, coloré selon la mesure.

    Pas de trait : main ouverte (au-dessus du seuil d'ouverture).
    Jaune        : entre les deux seuils, le pincement approche.
    Vert épais   : sous le seuil de fermeture, les doigts sont pincés.
    Le visiteur voit ainsi ce que « regarde » la machine pour décider.
    """
    if mesure is None:
        return
    pouce, index = _point(main.points[POUCE_BOUT]), _point(main.points[INDEX_BOUT])
    if mesure <= seuil_fermeture:
        couleur, epaisseur = VERT, 5
    elif mesure < seuil_ouverture:
        couleur, epaisseur = JAUNE, 3
    else:
        couleur, epaisseur = None, 0
    if couleur is not None:
        cv2.line(image, pouce, index, couleur, epaisseur, cv2.LINE_AA)
    cv2.circle(image, pouce, 7, JAUNE, -1, cv2.LINE_AA)
    cv2.circle(image, pouce, 7, NOIR, 2, cv2.LINE_AA)


def dessiner_curseur(image: np.ndarray, index, index_brut=None) -> None:
    """Dessine l'indicateur de l'index et un trait jusqu'au clavier.

    index      : position lissée (celle qui sert à choisir la touche).
    index_brut : position brute du modèle, en petit point rouge, pour voir
                 l'effet du lissage.
    """
    hauteur = image.shape[0]
    y_clavier = int(HAUT_CLAVIER * hauteur)
    x, y = _point(index)

    if y < y_clavier:
        cv2.line(image, (x, y), (x, y_clavier), VERT, 2, cv2.LINE_AA)
    cv2.circle(image, (x, y), 11, VERT, -1, cv2.LINE_AA)
    cv2.circle(image, (x, y), 11, NOIR, 2, cv2.LINE_AA)
    if index_brut is not None:
        cv2.circle(image, _point(index_brut), 3, ROUGE, -1, cv2.LINE_AA)


# ------------------------------------------------------------------ clavier

def _bornes_pixels(clavier: Clavier, numero: int, largeur: int) -> tuple:
    debut, fin = clavier.bornes_touche(numero)
    return (int(round(min(max(debut, 0.0), 1.0) * largeur)),
            int(round(min(max(fin, 0.0), 1.0) * largeur)))


def dessiner_clavier(image: np.ndarray, clavier: Clavier, touche_selectionnee: Optional[int],
                     touche_jouee: Optional[int] = None, attenue: bool = False,
                     touche_attendue: Optional[int] = None,
                     touche_erreur: Optional[int] = None) -> None:
    """Dessine les sept touches en transparence, en bas de l'image.

    touche_selectionnee : touche sous l'index (orange, liseré en haut).
    touche_jouee        : touche dont la note vient d'être déclenchée (vert, enfoncée).
    touche_erreur       : mauvaise note en mode apprentissage (rouge, enfoncée).
    touche_attendue     : prochaine note de la mélodie (bleu, cadre jaune).
    attenue             : clavier plus discret (pendant la calibration).
    """
    hauteur, largeur = image.shape[:2]
    y0, y1 = int(HAUT_CLAVIER * hauteur), int(BAS_CLAVIER * hauteur)
    enfoncement = max(4, (y1 - y0) // 20)   # une touche jouée « descend » de quelques pixels
    cadre_attendue = None

    for numero in range(clavier.nb_touches):
        x0, x1 = _bornes_pixels(clavier, numero, largeur)
        haut = y0
        if numero == touche_jouee:
            couleur, opacite = VERT, 0.85
            haut = y0 + enfoncement
        elif numero == touche_erreur:
            couleur, opacite = ROUGE, 0.85
            haut = y0 + enfoncement
        elif numero == touche_selectionnee:
            couleur, opacite = ORANGE, 0.70
        elif numero == touche_attendue:
            couleur, opacite = BLEU, 0.55
        else:
            couleur, opacite = BLANC, 0.15 if attenue else 0.45
        if haut > y0:
            # Espace laissé par la touche enfoncée : ombre sombre.
            _teinter(image[y0:haut, x0:x1], NOIR, 0.6)
        _teinter(image[haut:y1, x0:x1], couleur, opacite)
        cv2.rectangle(image, (x0, haut), (x1, y1), NOIR, 2)
        if numero == touche_selectionnee and haut == y0 and not attenue:
            cv2.rectangle(image, (x0 + 2, y0 + 2), (x1 - 2, y0 + 7), BLANC, -1)
        if numero == touche_attendue:
            cadre_attendue = (x0, x1)

        nom = NOTES[numero]
        en_valeur = numero in (touche_jouee, touche_erreur, touche_selectionnee)
        echelle = 0.95 if en_valeur else 0.8
        largeur_texte, _ = taille_texte(nom, echelle)
        ecrire(image, nom, ((x0 + x1 - largeur_texte) // 2, y1 - 15), BLANC, echelle)

    # Cadre de la touche attendue, dessiné en dernier pour rester visible
    # même si l'index est déjà dessus.
    if cadre_attendue is not None:
        cv2.rectangle(image, (cadre_attendue[0] + 3, y0 + 3), (cadre_attendue[1] - 3, y1 - 3),
                      JAUNE, 3)


def dessiner_note_jouee(image: np.ndarray, clavier: Clavier, touche: int, couleur: tuple) -> None:
    """Grande étiquette avec le nom de la note, juste au-dessus de la touche jouée."""
    hauteur, largeur = image.shape[:2]
    x0, x1 = _bornes_pixels(clavier, touche, largeur)
    nom = NOTES[touche]
    echelle = 1.3
    largeur_texte, hauteur_texte = taille_texte(nom, echelle)
    marge = int(10 * echelle)
    largeur_badge = largeur_texte + 2 * marge
    hauteur_badge = hauteur_texte + 2 * marge
    x = min(max((x0 + x1 - largeur_badge) // 2, 0), largeur - largeur_badge)
    y = int(HAUT_CLAVIER * hauteur) - hauteur_badge - 10
    dessiner_badge(image, nom, (x, y), couleur, echelle)


# ------------------------------------------------------ mélodie et courbe

def dessiner_melodie(image: np.ndarray, exercice, instant: float, y: int = 115) -> int:
    """Affiche la mélodie du mode apprentissage sur un fond sombre : titre, score, notes.

    Notes déjà jouées en vert, prochaine note encadrée en jaune, suivantes en blanc.
    y : ligne de base du titre. Renvoie l'ordonnée du bas du panneau.
    """
    nb = len(exercice.notes)
    titre = (f"{exercice.numero + 1}. {exercice.nom}   bonnes {exercice.bonnes}/{nb}   "
             f"erreurs {exercice.erreurs}   {exercice.duree(instant):.0f} s")
    fin = None
    if exercice.terminee:
        fin = (f"TERMINE : {exercice.bonnes} bonnes notes, {exercice.erreurs} erreur(s), "
               f"{exercice.duree(instant):.1f} s")

    # Largeur du panneau : la plus longue des lignes.
    tailles = [taille_texte(NOTES[numero], 0.7) for numero in exercice.notes]
    largeur_notes = sum(t[0] + 16 for t in tailles) - 16
    largeur = max(taille_texte(titre, 0.6)[0], largeur_notes,
                  taille_texte(fin, 0.7)[0] if fin else 0)
    bas = y + (82 if fin else 50)
    dessiner_panneau(image, MARGE - 6, y - 24, MARGE + largeur + 10, bas)

    ecrire(image, titre, (MARGE, y), echelle=0.6)
    x, y_notes = MARGE, y + 34
    for rang, numero in enumerate(exercice.notes):
        nom = NOTES[numero]
        largeur_texte, hauteur_texte = tailles[rang]
        if rang < exercice.position:
            couleur = VERT
        elif rang == exercice.position:
            couleur = JAUNE
            cv2.rectangle(image, (x - 5, y_notes - hauteur_texte - 7),
                          (x + largeur_texte + 5, y_notes + 8), JAUNE, 2)
        else:
            couleur = BLANC
        ecrire(image, nom, (x, y_notes), couleur, 0.7)
        x += largeur_texte + 16

    if fin:
        ecrire(image, fin, (MARGE, y + 68), VERT, 0.7)
    return bas


def dessiner_courbe(image: np.ndarray, valeurs, seuil_bas: float, seuil_haut: float,
                    coin: tuple = (15, 95), taille: tuple = (250, 90),
                    valeur_max: float = 1.2) -> None:
    """Trace l'évolution récente de la mesure de pincement, avec les deux seuils.

    valeurs : mesures les plus récentes (None quand la main était absente).
    Ligne rouge : seuil de fermeture. Ligne verte : seuil d'ouverture.
    """
    x0, y0 = coin
    largeur, hauteur = taille
    _teinter(image[y0:y0 + hauteur, x0:x0 + largeur], NOIR, 0.55)
    cv2.rectangle(image, (x0, y0), (x0 + largeur, y0 + hauteur), GRIS, 1)

    def ordonnee(valeur: float) -> int:
        valeur = min(max(valeur, 0.0), valeur_max)
        return int(y0 + hauteur - 1 - valeur / valeur_max * (hauteur - 2))

    cv2.line(image, (x0, ordonnee(seuil_bas)), (x0 + largeur, ordonnee(seuil_bas)), ROUGE, 1)
    cv2.line(image, (x0, ordonnee(seuil_haut)), (x0 + largeur, ordonnee(seuil_haut)), VERT, 1)

    valeurs = list(valeurs)
    if len(valeurs) < 2:
        return
    pas = largeur / (len(valeurs) - 1)
    precedent = None
    for i, valeur in enumerate(valeurs):
        if valeur is None:
            precedent = None
            continue
        point = (int(x0 + i * pas), ordonnee(valeur))
        if precedent is not None:
            cv2.line(image, precedent, point, BLANC, 2, cv2.LINE_AA)
        precedent = point


# ------------------------------------------------- écran complet (air_piano)

def dessiner_interface(image: np.ndarray, *, clavier: Clavier, main: Optional[Main],
                       index, index_brut, mesure: Optional[float],
                       texte_etat: str, couleur_etat: tuple,
                       touche: Optional[int], touche_verte: Optional[int],
                       touche_rouge: Optional[int], exercice, instant: float,
                       en_calibration: bool, restant_calibration: float, message: str,
                       main_absente: bool, mode: str, son_actif: bool, decision_mixte: bool,
                       details: bool, courbe, seuil_fermeture: float, seuil_ouverture: float,
                       ips: float, duree_detection_ms: float) -> None:
    """Dessine tout l'écran de air_piano.py. Ne fait que dessiner : aucune décision ici.

    exercice : exercice en cours en mode apprentissage, sinon None.
    message  : message temporaire à afficher ("" si aucun).
    """
    hauteur, largeur = image.shape[:2]

    # 1. Main (sous tout le reste) et trait pouce-index.
    if main is not None:
        if details:
            dessiner_main(image, main, pouce_et_index=True)
        dessiner_lien_pincement(image, main, mesure, seuil_fermeture, seuil_ouverture)

    # 2. Clavier, note jouée, curseur de l'index.
    dessiner_clavier(image, clavier, None if en_calibration else touche,
                     touche_jouee=None if en_calibration else touche_verte,
                     attenue=en_calibration,
                     touche_attendue=exercice.note_attendue() if exercice is not None else None,
                     touche_erreur=None if en_calibration else touche_rouge)
    if not en_calibration:
        if touche_rouge is not None:
            dessiner_note_jouee(image, clavier, touche_rouge, ROUGE)
        elif touche_verte is not None:
            dessiner_note_jouee(image, clavier, touche_verte, VERT)
    if index is not None:
        dessiner_curseur(image, index, index_brut if details else None)

    # 3. Bandeau du haut : état et touche (ligne 1), aide et réglages (ligne 2).
    dessiner_panneau(image, 0, 0, largeur, HAUTEUR_BANDEAU, opacite=0.6)
    dessiner_badge(image, texte_etat, (MARGE, 10), couleur_etat, 0.75)
    nom = NOTES[touche] if touche is not None and not en_calibration else "-"
    ecrire_a_droite(image, f"Touche : {nom}", 40, echelle=0.95)
    ecrire_fin(image, "m mode   1-3 melodie   i classifieur   c calibrer   r zone   d details   "
                      "q quitter", (MARGE, HAUTEUR_BANDEAU - 12))
    reglages = (f"{mode}{'' if son_actif else ' (sans son)'}  |  "
                f"{'seuils + classifieur' if decision_mixte else 'seuils'}")
    (largeur_reglages, _), _ = cv2.getTextSize(reglages, POLICE, 0.45, 1)
    ecrire_fin(image, reglages, (largeur - largeur_reglages - 15, HAUTEUR_BANDEAU - 12))

    # 4. Colonne de gauche : mélodie puis courbe de pincement.
    y = HAUTEUR_BANDEAU + 12
    if exercice is not None:
        y = dessiner_melodie(image, exercice, instant, y=y + 24) + 10
    if details:
        dessiner_courbe(image, courbe, seuil_fermeture, seuil_ouverture,
                        coin=(MARGE, y), taille=(250, 90))
        texte_mesure = "-" if mesure is None else f"{mesure:.2f}"
        ecrire(image, f"pincement {texte_mesure}", (MARGE, y + 112), echelle=0.55)
        ecrire(image, f"{ips:4.1f} images/s   detection {duree_detection_ms:4.1f} ms",
               (MARGE, y + 136), GRIS, 0.45)
        y += 140

    # 5. Messages au centre : sous la colonne de gauche, au-dessus du clavier.
    y_message = min(max(int(0.40 * hauteur), y + 45), int(HAUT_CLAVIER * hauteur) - 25)
    if en_calibration:
        ecrire_centre(image, f"CALIBRATION : balaye de gauche a droite ({restant_calibration:.0f} s)",
                      y_message, JAUNE, 0.8)
    elif message:
        ecrire_centre(image, message, y_message, JAUNE, 0.8)
    elif main_absente:
        ecrire_centre(image, "Montre ta main devant la camera", y_message, BLANC, 0.9)
