"""Air Piano - classifieur de pincement (utilisation en direct).

Le modèle est une régression logistique entraînée par entrainement.py
et enregistrée dans un petit fichier JSON. L'utiliser ne demande que
NumPy :

    z = somme des poids x caractéristiques centrées-réduites + biais
    probabilité = 1 / (1 + exp(-z))

Rôle dans l'application : il ne remplace pas la méthode par seuils, il
la VALIDE. Quand les seuils veulent déclencher une note, le classifieur
regarde la forme de la main à cet instant et peut refuser (par exemple
si la main est fermée en poing). La gestion du temps (une note par
pincement, réarmement) reste celle de la machine à états.
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np

from caracteristiques import NOMS


class ClassifieurPincement:
    def __init__(self, moyennes, ecarts, poids, biais: float, seuil: float = 0.5):
        self.moyennes = np.asarray(moyennes, dtype=np.float64)
        self.ecarts = np.asarray(ecarts, dtype=np.float64)
        self.poids = np.asarray(poids, dtype=np.float64)
        self.biais = float(biais)
        self.seuil = float(seuil)

    @classmethod
    def charger(cls, chemin) -> Optional["ClassifieurPincement"]:
        """Charge le modèle. Renvoie None s'il est absent ou incompatible."""
        try:
            donnees = json.loads(Path(chemin).read_text(encoding="utf-8"))
            if donnees["caracteristiques"] != NOMS:
                print("Modèle ignoré : il a été entraîné avec d'autres caractéristiques. "
                      "Relance entrainement.py.")
                return None
            return cls(donnees["moyennes"], donnees["ecarts"], donnees["poids"], donnees["biais"],
                       donnees.get("seuil", 0.5))
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def probabilite(self, caracteristiques: np.ndarray) -> float:
        """Probabilité que la main fasse un pincement volontaire (entre 0 et 1)."""
        z = float(np.dot(self.poids, (caracteristiques - self.moyennes) / self.ecarts) + self.biais)
        z = min(max(z, -50.0), 50.0)   # évite un dépassement numérique dans l'exponentielle
        return 1.0 / (1.0 + np.exp(-z))

    def accepte(self, caracteristiques: np.ndarray) -> bool:
        return self.probabilite(caracteristiques) > self.seuil
