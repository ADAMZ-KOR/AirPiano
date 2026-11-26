"""Air Piano - détection et suivi des points de la main.

On utilise le modèle préentraîné « MediaPipe Hands » (Google), qui est
livré à l'intérieur du paquet mediapipe : il n'y a rien à télécharger et
tout fonctionne hors connexion.

Il enchaîne deux réseaux de neurones :
1. un détecteur de paume, qui cherche la main dans toute l'image ;
2. un modèle de points, qui place 21 points caractéristiques dans la
   zone trouvée.

En mode vidéo, le détecteur de paume ne tourne que lorsque la main est
perdue : tant que le suivi tient, la zone de la main est déduite des
points de l'image précédente. C'est ce qui rend le traitement assez
rapide pour du temps réel sur processeur.
"""

from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

# Numéros des points utiles au projet (numérotation de MediaPipe Hands).
POIGNET = 0
POUCE_BOUT = 4
INDEX_BASE = 5
INDEX_BOUT = 8
MAJEUR_BASE = 9
AURICULAIRE_BASE = 17

NB_POINTS = 21

# Segments à tracer entre les points pour dessiner le squelette de la main.
CONNEXIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # pouce
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # majeur
    (9, 13), (13, 14), (14, 15), (15, 16),   # annulaire
    (13, 17), (17, 18), (18, 19), (19, 20),  # auriculaire
    (0, 17),                                 # bord de la paume
]


@dataclass
class Main:
    """Une main détectée dans une image.

    points      : tableau (21, 2), positions en pixels dans l'image de travail.
                  Un point peut sortir de l'image si la main est coupée par le bord.
    points_norm : tableau (21, 3), valeurs brutes du modèle : x et y entre 0 et 1,
                  z = profondeur relative au poignet (sans unité, peu précise).
    """

    points: np.ndarray
    points_norm: np.ndarray


class SuiviMain:
    """Détecte une seule main, image après image."""

    def __init__(self, complexite: int = 1, confiance_detection: float = 0.5,
                 confiance_suivi: float = 0.5):
        # complexite : 0 = modèle léger (plus rapide), 1 = modèle complet (plus précis).
        self._modele = mp.solutions.hands.Hands(
            static_image_mode=False,  # mode vidéo : suivi d'une image à l'autre
            max_num_hands=1,          # périmètre du projet : une seule main
            model_complexity=complexite,
            min_detection_confidence=confiance_detection,
            min_tracking_confidence=confiance_suivi,
        )

    def detecter(self, image_bgr: np.ndarray) -> Optional[Main]:
        """Renvoie la main trouvée dans l'image, ou None s'il n'y en a pas."""
        # OpenCV range les couleurs dans l'ordre B, V, R ; le modèle attend R, V, B.
        image_rvb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_rvb.flags.writeable = False  # évite une copie inutile dans MediaPipe
        resultat = self._modele.process(image_rvb)

        if not resultat.multi_hand_landmarks:
            return None

        reperes = resultat.multi_hand_landmarks[0].landmark
        points_norm = np.array([[p.x, p.y, p.z] for p in reperes], dtype=np.float32)

        hauteur, largeur = image_bgr.shape[:2]
        points = points_norm[:, :2] * np.array([largeur, hauteur], dtype=np.float32)
        return Main(points=points, points_norm=points_norm)

    def fermer(self) -> None:
        self._modele.close()
