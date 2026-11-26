"""Air Piano - accès à la webcam.

Rôle dans la chaîne de traitement : acquisition, redimensionnement et
effet miroir. Tout le reste du programme travaille sur l'« image de
travail » renvoyée par Camera.lire().

Lecture dans un fil d'exécution séparé
--------------------------------------
Mesure faite sur le Mac du projet : la webcam fournit 30 images/s (une
toutes les 33 ms), mais le traitement d'une image (détection, dessin,
affichage) prend environ 36 ms. Or, lue directement, la caméra fait
attendre l'image SUIVANTE à chaque lecture : après 36 ms de travail, il
fallait encore patienter 30 ms. Résultat : une image sur deux était
perdue et le programme tournait à 15 images/s.

Solution : un fil d'exécution lit la caméra en continu et ne garde que
la dernière image. La boucle principale prend cette image dès qu'elle
est prête, sans attendre, et peut demander dans combien de temps la
suivante arrivera (temps_avant_prochaine_image) pour décider si elle a
le temps de redessiner l'écran.
"""

import sys
import threading
import time
from typing import Optional

import cv2


class Camera:
    """Webcam qui fournit des images réduites et en miroir.

    - Redimensionnement : la webcam fournit du 1280 x 720. On réduit à
      960 pixels de large : la fenêtre tient sur l'écran du portable et il
      y a presque deux fois moins de pixels à convertir et à dessiner.
      Limite : on perd du détail, ce qui peut gêner si la main est très
      loin de la caméra.
    - Miroir : retournement horizontal, pour qu'un déplacement de la main
      vers la droite soit un déplacement vers la droite à l'écran. Il est
      fait AVANT la détection : toutes les coordonnées calculées ensuite
      sont donc directement celles de l'écran.
    """

    def __init__(self, numero: int = 0, largeur: int = 1280, hauteur: int = 720,
                 largeur_travail: int = 960, ips: Optional[int] = None,
                 fil_separe: bool = True):
        self.numero = numero
        self.largeur_travail = largeur_travail
        self.fil_separe = fil_separe
        # Instant d'arrivée de la dernière image renvoyée par lire() (horloge perf_counter).
        self.instant_image = 0.0
        # Durée estimée entre deux images de la caméra, en secondes (mise à jour en continu).
        self.periode = 1.0 / 30.0

        # Sur macOS, AVFoundation est le système natif d'accès aux caméras.
        # La caméra est ouverte dans le fil principal (exigé par macOS).
        if sys.platform == "darwin":
            self._capture = cv2.VideoCapture(numero, cv2.CAP_AVFOUNDATION)
        else:
            self._capture = cv2.VideoCapture(numero)

        # Ce sont des demandes : la caméra choisit la résolution la plus
        # proche qu'elle sait fournir.
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, largeur)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, hauteur)
        if ips is not None:
            self._capture.set(cv2.CAP_PROP_FPS, ips)  # demande facultative, peut être ignorée

        # État partagé entre le fil de lecture et la boucle principale.
        self._condition = threading.Condition()
        self._derniere = None        # dernière image brute reçue
        self._instant_derniere = 0.0
        self._numero_derniere = 0    # augmente à chaque nouvelle image
        self._numero_rendu = 0       # numéro de la dernière image donnée à lire()
        self._actif = False
        self._fil: Optional[threading.Thread] = None

        if self.fil_separe and self._capture.isOpened():
            self._actif = True
            self._fil = threading.Thread(target=self._lire_en_continu, daemon=True)
            self._fil.start()

    def est_ouverte(self) -> bool:
        return self._capture.isOpened()

    def _lire_en_continu(self) -> None:
        """Fil de lecture : attend chaque image de la caméra et garde la plus récente."""
        while self._actif:
            lue, image = self._capture.read()
            instant = time.perf_counter()
            if not lue or image is None:
                time.sleep(0.01)
                continue
            with self._condition:
                if self._numero_derniere > 0:
                    ecart = instant - self._instant_derniere
                    if 0.005 < ecart < 0.5:   # moyenne glissante, sans les valeurs aberrantes
                        self.periode = 0.9 * self.periode + 0.1 * ecart
                self._derniere = image
                self._instant_derniere = instant
                self._numero_derniere += 1
                self._condition.notify_all()

    def lire(self, delai_max: float = 0.2):
        """Renvoie l'image de travail (BGR, réduite, en miroir), ou None si aucune image n'arrive.

        Ne renvoie jamais deux fois la même image : s'il n'y en a pas de
        nouvelle, attend la suivante (au plus delai_max secondes).
        """
        if self.fil_separe:
            with self._condition:
                nouvelle = self._condition.wait_for(
                    lambda: self._numero_derniere != self._numero_rendu, timeout=delai_max)
                if not nouvelle:
                    return None
                image = self._derniere
                self.instant_image = self._instant_derniere
                self._numero_rendu = self._numero_derniere
        else:
            lue, image = self._capture.read()
            self.instant_image = time.perf_counter()
            if not lue or image is None:
                return None

        hauteur, largeur = image.shape[:2]
        if largeur > self.largeur_travail:
            echelle = self.largeur_travail / largeur
            taille = (self.largeur_travail, round(hauteur * echelle))
            # INTER_AREA moyenne les pixels : c'est l'interpolation adaptée
            # à une réduction (moins de crénelage et de bruit).
            image = cv2.resize(image, taille, interpolation=cv2.INTER_AREA)

        return cv2.flip(image, 1)

    def temps_avant_prochaine_image(self) -> float:
        """Temps estimé, en secondes, avant l'arrivée de la prochaine image de la caméra.

        Sert à la boucle principale pour savoir si elle a le temps de
        redessiner l'écran sans faire attendre l'image suivante. Négatif si
        cette image est sans doute déjà là. Infini en lecture directe.
        """
        if not self.fil_separe:
            return float("inf")
        with self._condition:
            if self._numero_derniere != self._numero_rendu:
                return 0.0
            return self._instant_derniere + self.periode - time.perf_counter()

    def fermer(self) -> None:
        self._actif = False
        if self._fil is not None:
            self._fil.join(timeout=1.0)
            self._fil = None
        self._capture.release()


def afficher_aide_camera(numero: int, script: str) -> None:
    """Message d'aide commun quand la caméra ne s'ouvre pas."""
    print(f"Impossible d'ouvrir la caméra {numero}.")
    print("- Autorise le Terminal : Réglages Système > Confidentialité et sécurité > Appareil photo,")
    print("  puis quitte complètement le Terminal (Cmd+Q) et relance-le.")
    print("- Ferme les applications qui utilisent la webcam (FaceTime, Zoom, Teams...).")
    print(f"- Essaie un autre numéro : python {script} --camera 1")
