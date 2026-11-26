"""Air Piano - mode apprentissage : mélodies et suivi d'un exercice.

Ce fichier ne contient que la logique (aucun dessin, aucun son) : il se
teste seul.

Règles de la première version :
- seule la SUITE des notes est évaluée, pas le rythme ;
- une bonne note fait avancer dans la mélodie ;
- une mauvaise note est comptée comme erreur et ne fait pas avancer ;
- le chronomètre démarre à la première note jouée et s'arrête à la dernière bonne note.
"""

from typing import Optional

from clavier import NOTES

# Trois airs traditionnels ou classiques, du domaine public, qui n'utilisent
# que les sept notes du clavier. Noms sans accents (affichage OpenCV).
MELODIES = [
    ("Au clair de la lune", "Do Do Do Re Mi Re Do Mi Re Re Do"),
    ("Ode a la joie", "Mi Mi Fa Sol Sol Fa Mi Re Do Do Re Mi Mi Re Re"),
    ("Frere Jacques", "Do Re Mi Do Do Re Mi Do Mi Fa Sol Mi Fa Sol"),
]

BONNE = "bonne"
MAUVAISE = "mauvaise"
IGNOREE = "ignoree"   # note jouée alors que l'exercice est déjà terminé


class Exercice:
    """Une mélodie en cours : où on en est, combien d'erreurs, combien de temps."""

    def __init__(self, numero: int):
        """numero : 0, 1 ou 2 (position dans MELODIES)."""
        self.numero = numero
        self.nom, suite = MELODIES[numero]
        self.notes = [NOTES.index(nom) for nom in suite.split()]
        self.position = 0                       # nombre de bonnes notes déjà jouées
        self.erreurs = 0
        self._debut: Optional[float] = None     # instant de la première note jouée
        self._fin: Optional[float] = None       # instant de la dernière bonne note

    @property
    def terminee(self) -> bool:
        return self.position >= len(self.notes)

    @property
    def bonnes(self) -> int:
        return self.position

    def note_attendue(self) -> Optional[int]:
        """Numéro de la prochaine touche à jouer, ou None si la mélodie est terminée."""
        return None if self.terminee else self.notes[self.position]

    def jouer(self, touche: int, instant: float) -> str:
        """Enregistre une note jouée et dit si elle était bonne."""
        if self.terminee:
            return IGNOREE
        if self._debut is None:
            self._debut = instant
        if touche == self.notes[self.position]:
            self.position += 1
            if self.terminee:
                self._fin = instant
            return BONNE
        self.erreurs += 1
        return MAUVAISE

    def duree(self, instant: float) -> float:
        """Durée de l'exercice en secondes (figée une fois la mélodie terminée)."""
        if self._debut is None:
            return 0.0
        fin = self._fin if self._fin is not None else instant
        return max(0.0, fin - self._debut)

    def resume(self, instant: float) -> str:
        return (f"{self.nom} : {self.bonnes} bonnes notes sur {len(self.notes)}, "
                f"{self.erreurs} erreur(s), {self.duree(instant):.1f} s")
