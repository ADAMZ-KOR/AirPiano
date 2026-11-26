"""Air Piano - caractéristiques de la main pour la couche décisionnelle.

Ce fichier transforme les 21 points de la main en un petit vecteur de
nombres (les « caractéristiques ») que le classifieur utilise pour dire
si la main est en train de faire un pincement volontaire.

Il est utilisé à l'identique pour l'entraînement (sur les sessions
enregistrées) et en direct (dans l'application) : c'est ce qui garantit
que le modèle voit les mêmes grandeurs dans les deux cas.

Choix de conception
- Toutes les distances sont divisées par la taille de la main : elles ne
  dépendent presque plus de l'éloignement à la caméra.
- Les variations dans le temps sont calculées sur une durée fixe (0,1 s
  et 0,2 s), pas sur un nombre d'images : l'enregistrement et le jeu en
  direct ne tournent pas à la même cadence.
- Le calcul est causal : il n'utilise que le passé, comme en direct.
"""

from collections import deque

import numpy as np

from suivi_main import AURICULAIRE_BASE, INDEX_BASE, INDEX_BOUT, MAJEUR_BASE, POIGNET, POUCE_BOUT

# Autres points utilisés ici (numérotation MediaPipe Hands).
INDEX_MILIEU = 6
MAJEUR_BOUT, ANNULAIRE_BASE, ANNULAIRE_BOUT, AURICULAIRE_BOUT = 12, 13, 16, 20

NOMS = [
    "pincement",            # distance pouce-index / taille de la main (la mesure des seuils)
    "var_pincement_0.1s",   # variation de cette mesure sur 0,1 s (négative = fermeture)
    "var_pincement_0.2s",   # idem sur 0,2 s
    "pouce_majeur",         # distance bout du pouce - bout du majeur
    "pouce_annulaire",      # distance bout du pouce - bout de l'annulaire
    "pouce_auriculaire",    # distance bout du pouce - bout de l'auriculaire
    "pouce_milieu_index",   # distance bout du pouce - articulation du milieu de l'index
    "extension_index",      # doigt tendu (grand) ou replié (petit)
    "extension_majeur",
    "extension_annulaire",
    "extension_auriculaire",
    "largeur_paume",        # largeur / longueur de la paume : petite si la main est de profil
    "profondeur_pouce_index",   # écart de profondeur (z) entre le pouce et l'index
    "profondeur_paume",     # écart de profondeur entre les deux bords de la paume (main tournée)
    "vitesse_index",        # vitesse du bout de l'index, en tailles de main par seconde
    "vitesse_poignet",      # vitesse du poignet
]


def _distance(points: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(points[a, :2] - points[b, :2]))


class ExtracteurCaracteristiques:
    """Calcule le vecteur de caractéristiques image après image."""

    def __init__(self, largeur: int = 960, hauteur: int = 540, memoire: float = 0.5):
        self.largeur = largeur
        self.hauteur = hauteur
        self.memoire = memoire
        self._historique = deque()   # (instant, pincement, index_xy, poignet_xy)

    def reinitialiser(self) -> None:
        """À appeler quand la main disparaît."""
        self._historique.clear()

    def _dans_le_passe(self, instant: float):
        """Valeurs interpolées à un instant passé, ou None si l'historique est trop court."""
        h = self._historique
        if not h or h[0][0] > instant:
            return None
        for (t0, *v0), (t1, *v1) in zip(h, list(h)[1:]):
            if t0 <= instant <= t1:
                a = 0.0 if t1 == t0 else (instant - t0) / (t1 - t0)
                return [(1 - a) * np.asarray(x0) + a * np.asarray(x1) for x0, x1 in zip(v0, v1)]
        return [np.asarray(x) for x in h[-1][1:]]

    def calculer(self, points_norm: np.ndarray, instant: float) -> np.ndarray:
        """points_norm : tableau (21, 3) du modèle (x, y entre 0 et 1, z relatif). Renvoie le vecteur."""
        # Passage en pixels pour que les distances soient les mêmes dans les deux directions.
        p = np.empty((21, 3), dtype=np.float64)
        p[:, 0] = points_norm[:, 0] * self.largeur
        p[:, 1] = points_norm[:, 1] * self.hauteur
        p[:, 2] = points_norm[:, 2] * self.largeur   # z est exprimé à l'échelle de la largeur

        taille = max(_distance(p, POIGNET, MAJEUR_BASE), 1e-6)
        pincement = _distance(p, POUCE_BOUT, INDEX_BOUT) / taille

        def extension(bout: int, base: int) -> float:
            return _distance(p, bout, POIGNET) / max(_distance(p, base, POIGNET), 1e-6)

        # --- Grandeurs du passé (0,1 s et 0,2 s plus tôt) ---
        index_xy, poignet_xy = p[INDEX_BOUT, :2].copy(), p[POIGNET, :2].copy()
        var_01 = var_02 = vitesse_index = vitesse_poignet = 0.0
        passe_01 = self._dans_le_passe(instant - 0.1)
        passe_02 = self._dans_le_passe(instant - 0.2)
        if passe_01 is not None:
            var_01 = pincement - float(passe_01[0])
            vitesse_index = float(np.linalg.norm(index_xy - passe_01[1])) / taille / 0.1
            vitesse_poignet = float(np.linalg.norm(poignet_xy - passe_01[2])) / taille / 0.1
        if passe_02 is not None:
            var_02 = pincement - float(passe_02[0])

        self._historique.append((instant, pincement, index_xy, poignet_xy))
        while self._historique and self._historique[0][0] < instant - self.memoire:
            self._historique.popleft()

        return np.array([
            pincement,
            var_01,
            var_02,
            _distance(p, POUCE_BOUT, MAJEUR_BOUT) / taille,
            _distance(p, POUCE_BOUT, ANNULAIRE_BOUT) / taille,
            _distance(p, POUCE_BOUT, AURICULAIRE_BOUT) / taille,
            _distance(p, POUCE_BOUT, INDEX_MILIEU) / taille,
            extension(INDEX_BOUT, INDEX_BASE),
            extension(MAJEUR_BOUT, MAJEUR_BASE),
            extension(ANNULAIRE_BOUT, ANNULAIRE_BASE),
            extension(AURICULAIRE_BOUT, AURICULAIRE_BASE),
            _distance(p, INDEX_BASE, AURICULAIRE_BASE) / taille,
            (p[POUCE_BOUT, 2] - p[INDEX_BOUT, 2]) / taille,
            (p[INDEX_BASE, 2] - p[AURICULAIRE_BASE, 2]) / taille,
            vitesse_index,
            vitesse_poignet,
        ], dtype=np.float64)


def charger_session(chemin) -> dict:
    """Lit un fichier de session de collecte.py.

    Renvoie un dictionnaire : t, creneau, main (0/1), mesure, points (N, 21, 3), type.
    """
    import csv

    with open(chemin, encoding="utf-8") as fichier:
        lignes = list(csv.DictReader(fichier))
    nb = len(lignes)
    points = np.full((nb, 21, 3), np.nan)
    for i, ligne in enumerate(lignes):
        if ligne["main"] == "1":
            for k in range(21):
                points[i, k] = (float(ligne[f"x{k}"]), float(ligne[f"y{k}"]), float(ligne[f"z{k}"]))
    return {
        "nom": str(chemin).replace("\\", "/").split("/")[-1],
        "type": lignes[0]["type"] if lignes else "",
        "t": np.array([float(ligne["t"]) for ligne in lignes]),
        "creneau": np.array([int(ligne["creneau"]) for ligne in lignes]),
        "main": np.array([int(ligne["main"]) for ligne in lignes]),
        "mesure": np.array([float(ligne["mesure"]) if ligne["mesure"] else np.nan for ligne in lignes]),
        "points": points,
    }


def caracteristiques_session(session: dict, largeur: int = 960, hauteur: int = 540) -> np.ndarray:
    """Caractéristiques de toutes les images d'une session (lignes NaN quand la main est absente)."""
    extracteur = ExtracteurCaracteristiques(largeur, hauteur)
    sortie = np.full((len(session["t"]), len(NOMS)), np.nan)
    for i, (instant, presente) in enumerate(zip(session["t"], session["main"])):
        if presente:
            sortie[i] = extracteur.calculer(session["points"][i], float(instant))
        else:
            extracteur.reinitialiser()
    return sortie
