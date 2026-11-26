"""Air Piano - clavier virtuel : géométrie, sélection et calibration.

Ce fichier ne dessine rien : il ne contient que la logique, ce qui
permet de la tester sans caméra ni écran.

Disposition retenue
- Sept touches côte à côte. La touche est choisie par la position
  HORIZONTALE de l'index seulement : chaque touche est une colonne.
  La hauteur de la main est libre, ce qui permet de garder le coude
  posé et de ne pas viser une petite cible.
- Le clavier n'occupe pas toute la largeur de l'image : si l'index
  devait aller jusqu'au bord, une partie de la main sortirait du champ
  et le suivi se perdrait. La « zone active » laisse donc une marge de
  chaque côté ; la calibration l'adapte à la position de l'utilisateur.

Toutes les positions sont des fractions de la largeur de l'image
(0 = bord gauche, 1 = bord droit, après l'effet miroir).
"""

import json
import math
from pathlib import Path
from typing import Optional

import numpy as np

# Sans accents : les polices d'OpenCV ne savent pas les afficher.
NOTES = ["Do", "Re", "Mi", "Fa", "Sol", "La", "Si"]

ZONE_GAUCHE_DEFAUT = 0.10
ZONE_DROITE_DEFAUT = 0.90
LARGEUR_ZONE_MIN = 0.35   # en dessous, les touches seraient trop étroites
BORD_MIN, BORD_MAX = 0.02, 0.98


class Clavier:
    def __init__(self, gauche: float = ZONE_GAUCHE_DEFAUT, droite: float = ZONE_DROITE_DEFAUT,
                 marge_hysteresis: float = 0.15):
        self.nb_touches = len(NOTES)
        self.gauche = gauche
        self.droite = droite
        # Hystérésis : pour quitter une touche, l'index doit dépasser sa
        # frontière de 15 % d'une largeur de touche. Sans cela, un index posé
        # sur une frontière ferait clignoter la sélection entre deux touches.
        self.marge_hysteresis = marge_hysteresis
        self.touche: Optional[int] = None  # touche sélectionnée, ou None

    # ----- Géométrie -----

    def bornes_touche(self, numero: int) -> tuple:
        """Bords gauche et droit d'une touche, en fraction de la largeur de l'image."""
        largeur_touche = (self.droite - self.gauche) / self.nb_touches
        debut = self.gauche + numero * largeur_touche
        return debut, debut + largeur_touche

    def _position_en_touches(self, x: float) -> float:
        """Position de l'index en « largeurs de touche » : 2.5 = milieu de la 3e touche."""
        return (x - self.gauche) / (self.droite - self.gauche) * self.nb_touches

    # ----- Sélection -----

    def mettre_a_jour(self, x: Optional[float]) -> Optional[int]:
        """Met à jour la touche sélectionnée à partir de la position de l'index.

        x : position horizontale de l'index (fraction de la largeur), ou None
            si la main est absente.
        """
        if x is None:
            self.touche = None
            return None

        position = self._position_en_touches(x)
        if self.touche is None:
            changer = True
        else:
            # On ne change que si l'index a vraiment quitté la touche actuelle.
            changer = (position < self.touche - self.marge_hysteresis
                       or position > self.touche + 1 + self.marge_hysteresis)
        if changer:
            # Hors de la zone, on reste sur la touche du bord.
            self.touche = int(min(max(math.floor(position), 0), self.nb_touches - 1))
        return self.touche

    # ----- Zone active et calibration -----

    def definir_zone(self, gauche: float, droite: float) -> bool:
        gauche = max(BORD_MIN, gauche)
        droite = min(BORD_MAX, droite)
        if droite - gauche < LARGEUR_ZONE_MIN:
            return False
        self.gauche, self.droite = gauche, droite
        self.touche = None
        return True

    def zone_par_defaut(self) -> None:
        self.definir_zone(ZONE_GAUCHE_DEFAUT, ZONE_DROITE_DEFAUT)

    def calibrer_depuis_balayage(self, positions: list) -> bool:
        """Règle la zone à partir des positions de l'index pendant un balayage gauche-droite.

        Les deux extrémités atteintes deviennent le CENTRE de la première et
        de la dernière touche : toutes les touches sont donc atteignables
        sans forcer. Renvoie False si le balayage est trop court.
        """
        if len(positions) < 10:
            return False
        # Centiles plutôt que min/max : on ignore quelques valeurs aberrantes.
        x_min, x_max = np.percentile(positions, [2, 98])
        demi_touche = (x_max - x_min) / (self.nb_touches - 1) / 2.0
        return self.definir_zone(float(x_min - demi_touche), float(x_max + demi_touche))

    # ----- Sauvegarde -----

    def sauvegarder(self, chemin: Path) -> None:
        donnees = {"gauche": round(self.gauche, 4), "droite": round(self.droite, 4)}
        Path(chemin).write_text(json.dumps(donnees, indent=2), encoding="utf-8")

    def charger(self, chemin: Path) -> bool:
        """Recharge une calibration enregistrée. Renvoie False si elle est absente ou invalide."""
        try:
            donnees = json.loads(Path(chemin).read_text(encoding="utf-8"))
            return self.definir_zone(float(donnees["gauche"]), float(donnees["droite"]))
        except (OSError, ValueError, KeyError, TypeError):
            return False
