"""Air Piano - génération et lecture des sons.

Les sept notes sont SYNTHÉTISÉES par le programme au démarrage (aucun
fichier audio, donc aucune question de licence), puis gardées en
mémoire : au moment de jouer, il n'y a plus aucun calcul à faire.

Lecture sans blocage : un flux audio reste ouvert en permanence. Le
système audio appelle régulièrement la fonction _rappel() depuis son
propre fil d'exécution pour demander les prochains échantillons. Jouer
une note revient donc à changer ce que cette fonction renvoie : la
boucle vidéo n'attend jamais le son.

Une seule note à la fois : une nouvelle note remplace la précédente,
avec un fondu très court pour éviter un « clic ».

Test seul (joue la gamme, sans caméra) :
    python son.py
"""

import threading
import time
from typing import Optional

import numpy as np

FREQUENCE_ECHANTILLONNAGE = 44100  # échantillons par seconde

# Fréquences de la gamme de do majeur, octave 4 (la = 440 Hz), dans l'ordre de clavier.NOTES.
FREQUENCES = [261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88]

DUREE_NOTE = 1.2        # secondes (durée fixe)
DUREE_FONDU = 0.015     # fondu de sortie de la note remplacée (secondes)


def synthetiser_note(frequence: float, duree: float = DUREE_NOTE, volume: float = 0.5) -> np.ndarray:
    """Fabrique une note : une fondamentale et quelques harmoniques qui s'éteignent.

    - Synthèse additive : somme de sinusoïdes aux fréquences f, 2f, 3f...
      Les harmoniques donnent un timbre plus riche qu'une sinusoïde seule.
    - Chaque harmonique décroît de façon exponentielle, les aiguës plus vite :
      c'est ce qui évoque une corde frappée.
    - Attaque de 5 ms et fin en fondu, pour éviter les « clics ».
    """
    nb = int(duree * FREQUENCE_ECHANTILLONNAGE)
    t = np.arange(nb) / FREQUENCE_ECHANTILLONNAGE

    onde = np.zeros(nb)
    for rang, amplitude in [(1, 1.0), (2, 0.5), (3, 0.25), (4, 0.12), (5, 0.06)]:
        extinction = np.exp(-t * (2.5 + 0.8 * rang))
        onde += amplitude * extinction * np.sin(2.0 * np.pi * frequence * rang * t)

    onde *= np.minimum(t / 0.005, 1.0)                      # attaque
    nb_fin = int(0.03 * FREQUENCE_ECHANTILLONNAGE)
    onde[-nb_fin:] *= np.linspace(1.0, 0.0, nb_fin)         # fin en fondu

    onde *= volume / np.max(np.abs(onde))                   # même niveau pour toutes les notes
    return onde.astype(np.float32)


class Synthe:
    """Prépare les notes et les joue sans bloquer le programme."""

    def __init__(self, volume: float = 0.5):
        self.notes = [synthetiser_note(f, volume=volume) for f in FREQUENCES]
        self._rampe = np.linspace(1.0, 0.0, int(DUREE_FONDU * FREQUENCE_ECHANTILLONNAGE),
                                  dtype=np.float32)
        self._verrou = threading.Lock()
        self._courant: Optional[np.ndarray] = None   # note en cours
        self._position = 0
        self._ancien: Optional[np.ndarray] = None    # note précédente, en train de s'éteindre
        self._position_ancien = 0
        self._position_rampe = 0

        self.actif = False
        self.latence_ms: Optional[float] = None      # latence de sortie annoncée par le système
        self._flux = None
        try:
            import sounddevice  # importé ici : le reste du fichier se teste sans carte son

            self._flux = sounddevice.OutputStream(
                samplerate=FREQUENCE_ECHANTILLONNAGE, channels=1, dtype="float32",
                blocksize=256, latency="low", callback=self._rappel)
            self._flux.start()
            self.latence_ms = float(self._flux.latency) * 1000.0
            self.actif = True
        except Exception as erreur:
            # Le piano reste utilisable sans le son (affichage seul).
            print(f"Attention : impossible d'ouvrir la sortie audio ({erreur}). Pas de son.")

    def jouer(self, numero: int) -> None:
        """Lance la note demandée (0 = Do ... 6 = Si). Retourne immédiatement."""
        with self._verrou:
            if self._courant is not None:
                # La note en cours devient « l'ancienne » et s'éteint en 15 ms.
                self._ancien = self._courant
                self._position_ancien = self._position
                self._position_rampe = 0
            self._courant = self.notes[numero]
            self._position = 0

    def _melanger(self, nb: int) -> np.ndarray:
        """Renvoie les nb prochains échantillons à envoyer aux haut-parleurs."""
        bloc = np.zeros(nb, dtype=np.float32)
        with self._verrou:
            if self._courant is not None:
                morceau = self._courant[self._position:self._position + nb]
                bloc[:len(morceau)] += morceau
                self._position += nb
                if self._position >= len(self._courant):
                    self._courant = None

            if self._ancien is not None:
                n = min(nb, len(self._rampe) - self._position_rampe,
                        len(self._ancien) - self._position_ancien)
                if n > 0:
                    bloc[:n] += (self._ancien[self._position_ancien:self._position_ancien + n]
                                 * self._rampe[self._position_rampe:self._position_rampe + n])
                    self._position_ancien += n
                    self._position_rampe += n
                if (n <= 0 or self._position_rampe >= len(self._rampe)
                        or self._position_ancien >= len(self._ancien)):
                    self._ancien = None
        return np.clip(bloc, -1.0, 1.0)

    def _rappel(self, sortie, nb_echantillons, temps, statut) -> None:
        """Appelée par le système audio, dans son propre fil d'exécution."""
        sortie[:, 0] = self._melanger(nb_echantillons)

    def fermer(self) -> None:
        if self._flux is not None:
            self._flux.stop()
            self._flux.close()
            self._flux = None
        self.actif = False


if __name__ == "__main__":
    from clavier import NOTES

    synthe = Synthe()
    if synthe.actif:
        print(f"Sortie audio ouverte (latence annoncée : {synthe.latence_ms:.0f} ms). Gamme :")
        for numero, nom in enumerate(NOTES):
            print(f"  {nom}")
            synthe.jouer(numero)
            time.sleep(0.5)
        time.sleep(1.0)
    synthe.fermer()
