"""Air Piano - lissage temporel des positions (filtre « 1 euro »).

Problème : d'une image à l'autre, les points renvoyés par le modèle
tremblent de quelques pixels, même si la main est immobile. Sans
lissage, la touche sélectionnée peut clignoter entre deux voisines.

Un filtre passe-bas simple oblige à choisir : fort lissage (stable mais
en retard sur les mouvements) ou faible lissage (réactif mais tremblant).
Le filtre « 1 euro » adapte ce réglage à la vitesse :
- main lente  -> fréquence de coupure basse -> fort lissage ;
- main rapide -> fréquence de coupure haute -> peu de retard.

Référence : G. Casiez, N. Roussel, D. Vogel, « 1 € Filter: A Simple
Speed-based Low-pass Filter for Noisy Input in Interactive Systems »,
CHI 2012.

Limite : il reste toujours un léger retard, et les deux réglages
(coupure_min, beta) se choisissent par essais.
"""

import math
from typing import Optional

import numpy as np


def _coefficient(frequence_coupure: float, dt: float) -> float:
    """Coefficient alpha d'un passe-bas du premier ordre, pour un pas de temps dt (s)."""
    tau = 1.0 / (2.0 * math.pi * frequence_coupure)
    return 1.0 / (1.0 + tau / dt)


class FiltreUnEuro:
    """Filtre « 1 euro » pour une valeur (une coordonnée)."""

    def __init__(self, coupure_min: float = 1.5, beta: float = 0.01,
                 coupure_derivee: float = 1.0):
        # coupure_min : fréquence de coupure (Hz) quand la main est immobile.
        #               Plus elle est basse, moins ça tremble, plus il y a de retard.
        # beta        : augmentation de la coupure avec la vitesse (ici en pixels/s).
        #               Plus il est grand, moins il y a de retard en mouvement rapide.
        self.coupure_min = coupure_min
        self.beta = beta
        self.coupure_derivee = coupure_derivee
        self.reinitialiser()

    def reinitialiser(self) -> None:
        self._t_precedent: Optional[float] = None
        self._brut_precedent = 0.0
        self._valeur = 0.0
        self._vitesse = 0.0

    def filtrer(self, valeur: float, t: float) -> float:
        """Renvoie la valeur lissée. t est l'instant de la mesure, en secondes."""
        if self._t_precedent is None:
            self._t_precedent = t
            self._brut_precedent = valeur
            self._valeur = valeur
            self._vitesse = 0.0
            return valeur

        dt = t - self._t_precedent
        if dt <= 0:
            return self._valeur
        self._t_precedent = t

        # 1. Vitesse instantanée, elle-même lissée (sinon elle est très bruitée).
        vitesse_brute = (valeur - self._brut_precedent) / dt
        self._brut_precedent = valeur
        a_vitesse = _coefficient(self.coupure_derivee, dt)
        self._vitesse = a_vitesse * vitesse_brute + (1.0 - a_vitesse) * self._vitesse

        # 2. Fréquence de coupure adaptée à la vitesse.
        coupure = self.coupure_min + self.beta * abs(self._vitesse)

        # 3. Passe-bas sur la valeur.
        a = _coefficient(coupure, dt)
        self._valeur = a * valeur + (1.0 - a) * self._valeur
        return self._valeur


class FiltrePoint:
    """Filtre « 1 euro » pour un point (x, y) en pixels."""

    def __init__(self, coupure_min: float = 1.5, beta: float = 0.01):
        self._fx = FiltreUnEuro(coupure_min, beta)
        self._fy = FiltreUnEuro(coupure_min, beta)

    def reinitialiser(self) -> None:
        """À appeler quand la main disparaît, pour ne pas relier deux apparitions."""
        self._fx.reinitialiser()
        self._fy.reinitialiser()

    def filtrer(self, point, t: float) -> np.ndarray:
        x = self._fx.filtrer(float(point[0]), t)
        y = self._fy.filtrer(float(point[1]), t)
        return np.array([x, y], dtype=np.float32)
