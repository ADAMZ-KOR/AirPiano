"""Air Piano - reconnaissance du pincement pouce-index et décision de jouer.

Trois éléments, volontairement séparés :

1. mesurer_pincement() : une MESURE sur une image (distance normalisée).
2. DetecteurPincement  : la DÉCISION dans le temps (une note par pincement),
   sous forme de machine à états avec deux seuils.
3. MemoireSelection    : retrouver la touche visée juste AVANT le geste,
   car pincer déplace le bout de l'index.

Ce fichier ne dépend ni de la caméra ni de l'écran : il se teste seul.
"""

from collections import deque
from typing import Optional

import numpy as np

from suivi_main import INDEX_BOUT, MAJEUR_BASE, POIGNET, POUCE_BOUT, Main

# États de la machine à états.
ETAT_ABSENTE = "absente"   # aucune main dans l'image
ETAT_ATTENTE = "attente"   # main présente mais pas encore vue ouverte : rien ne peut être joué
ETAT_PRET = "pret"         # main ouverte : un pincement jouera une note
ETAT_PINCE = "pince"       # pincement en cours : il faut relâcher avant de rejouer

# Réglages obtenus en rejouant deux sessions réelles (journaux du 25 novembre 2026) :
# - doigts joints, la mesure vaut 0,09 à 0,22 ;
# - entre deux notes rapprochées, la main ne se rouvre souvent que jusqu'à 0,30-0,40 :
#   avec un seuil d'ouverture à 0,40, une partie des pincements était ignorée ;
# - pendant un pincement tenu, la mesure remonte parfois jusqu'à 0,31-0,36 le temps
#   d'une image : avec un seuil à 0,32 sans confirmation, cela créait des notes en double.
# D'où un seuil d'ouverture bas (0,32) mais CONFIRMÉ dans le temps.
SEUIL_FERMETURE_DEFAUT = 0.25
SEUIL_OUVERTURE_DEFAUT = 0.32
SEUIL_OUVERTURE_FRANCHE_DEFAUT = 0.45   # au-dessus, la réouverture est acceptée tout de suite
DUREE_OUVERTURE_DEFAUT = 0.05           # sinon elle doit durer au moins 50 ms


def mesurer_pincement(main: Main) -> float:
    """Distance pouce-index divisée par la taille de la main.

    - Distance : entre le bout du pouce et le bout de l'index, en pixels.
    - Taille de la main : distance du poignet à la base du majeur. Les deux
      distances grandissent ensemble quand la main s'approche de la caméra,
      donc leur rapport ne dépend presque plus de l'éloignement.

    Repères mesurés : 0,1 à 0,2 doigts joints, environ 0,5 pouce et index
    rapprochés (posture de jeu), 1 main grande ouverte.

    Limites : la mesure est faite dans l'image (2D). Si la main bascule vers
    la caméra, la paume paraît plus courte et le rapport augmente ; si le
    pouce et l'index sont alignés avec la caméra, ils paraissent joints.
    """
    points = main.points
    taille = float(np.linalg.norm(points[MAJEUR_BASE] - points[POIGNET]))
    if taille < 1e-6:
        return float("inf")
    distance = float(np.linalg.norm(points[POUCE_BOUT] - points[INDEX_BOUT]))
    return distance / taille


class DetecteurPincement:
    """Transforme la mesure image par image en événements « note à jouer ».

    Règles :
    - Une note est déclenchée au passage PRET -> PINCE, donc une seule fois
      par pincement : maintenir les doigts joints ne rejoue rien.
    - Deux seuils (hystérésis) : il faut descendre sous seuil_fermeture pour
      pincer, puis remonter au-dessus de seuil_ouverture pour relâcher.
      Entre les deux, l'état ne change pas.
    - Anti-rebond à la réouverture : pour réarmer, la mesure doit rester
      au-dessus de seuil_ouverture pendant duree_ouverture secondes, ou
      dépasser d'un coup seuil_ouverture_franche. Une remontée brève et
      faible pendant un pincement tenu ne produit donc pas de seconde note.
      La durée est exprimée en secondes, pas en images, pour que le
      comportement ne dépende pas de la cadence de la caméra.
    - Une main qui apparaît (ou réapparaît) ne joue jamais : elle passe par
      ATTENTE et doit d'abord être vue ouverte.
    - images_fermeture : nombre d'images consécutives exigées pour valider
      un pincement. 1 = réaction immédiate ; 2 filtre une mesure aberrante
      isolée, au prix d'une image de retard.
    """

    def __init__(self, seuil_fermeture: float = SEUIL_FERMETURE_DEFAUT,
                 seuil_ouverture: float = SEUIL_OUVERTURE_DEFAUT,
                 images_fermeture: int = 1,
                 duree_ouverture: float = DUREE_OUVERTURE_DEFAUT,
                 seuil_ouverture_franche: float = SEUIL_OUVERTURE_FRANCHE_DEFAUT):
        if not seuil_fermeture < seuil_ouverture:
            raise ValueError("Le seuil de fermeture doit être inférieur au seuil d'ouverture.")
        self.seuil_fermeture = seuil_fermeture
        self.seuil_ouverture = seuil_ouverture
        self.seuil_ouverture_franche = max(seuil_ouverture_franche, seuil_ouverture)
        self.duree_ouverture = max(0.0, duree_ouverture)
        self.images_fermeture = max(1, images_fermeture)
        self.etat = ETAT_ABSENTE
        self._compteur = 0                              # images consécutives sous le seuil de fermeture
        self._debut_ouverture: Optional[float] = None   # instant où la mesure est repassée au-dessus

    def mettre_a_jour(self, mesure: Optional[float], instant: float) -> bool:
        """À appeler à chaque image. Renvoie True à l'instant où une note doit être jouée.

        mesure  : résultat de mesurer_pincement(), ou None si la main est absente.
        instant : instant de l'image, en secondes.
        """
        if mesure is None:
            self.etat = ETAT_ABSENTE
            self._compteur = 0
            self._debut_ouverture = None
            return False

        if self.etat == ETAT_ABSENTE:
            self.etat = ETAT_ATTENTE
            self._compteur = 0
            self._debut_ouverture = None
            # On continue : si la main est déjà ouverte, elle est prête tout de suite.

        if self.etat == ETAT_PRET:
            if mesure < self.seuil_fermeture:
                self._compteur += 1
                if self._compteur >= self.images_fermeture:
                    self.etat = ETAT_PINCE
                    self._compteur = 0
                    self._debut_ouverture = None
                    return True
            else:
                self._compteur = 0
            return False

        # ETAT_ATTENTE ou ETAT_PINCE : on attend que la main s'ouvre.
        if mesure > self.seuil_ouverture:
            if self._debut_ouverture is None:
                self._debut_ouverture = instant
            if (self.etat == ETAT_ATTENTE
                    or mesure > self.seuil_ouverture_franche
                    or instant - self._debut_ouverture >= self.duree_ouverture):
                self.etat = ETAT_PRET
                self._debut_ouverture = None
        else:
            self._debut_ouverture = None
        return False


class MemoireSelection:
    """Garde l'historique récent des touches sélectionnées.

    Pourquoi : pendant le pincement, le bout de l'index descend vers le
    pouce et peut glisser sur la touche voisine. Au déclenchement, on joue
    donc la touche qui était sélectionnée un court instant AVANT le geste.

    Ce retard est un compromis : trop court, on subit le glissement de
    l'index ; trop long, si l'on pince dès l'arrivée sur une touche, c'est
    la touche précédente qui est jouée.
    """

    def __init__(self, duree: float = 1.0):
        self.duree = duree
        self._historique = deque()  # couples (instant, numéro de touche)

    def vider(self) -> None:
        self._historique.clear()

    def ajouter(self, instant: float, touche: Optional[int]) -> None:
        if touche is None:
            return
        self._historique.append((instant, touche))
        while self._historique and self._historique[0][0] < instant - self.duree:
            self._historique.popleft()

    def touche_a(self, instant: float) -> Optional[int]:
        """Touche qui était sélectionnée à l'instant donné (ou la plus ancienne connue)."""
        if not self._historique:
            return None
        resultat = self._historique[0][1]
        for t, touche in self._historique:
            if t > instant:
                break
            resultat = touche
        return resultat
