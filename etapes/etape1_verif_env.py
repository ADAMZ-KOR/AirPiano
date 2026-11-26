"""Air Piano - Étape 1 : vérification de l'environnement.

Objectif : confirmer que Python et les bibliothèques du projet sont
installés dans les bonnes versions, avant d'écrire la moindre ligne
de traitement d'image.

Lancement (environnement virtuel activé) :
    python etapes/etape1_verif_env.py
"""

import importlib
import platform
import sys

# mediapipe 0.10.21 n'existe que pour ces versions de Python.
PYTHON_MIN = (3, 9)
PYTHON_MAX = (3, 12)

# (nom du module à importer, nom affiché, version attendue ou None)
MODULES = [
    ("numpy", "numpy", "1.26.4"),
    ("cv2", "opencv-contrib-python", "4.11.0"),
    ("mediapipe", "mediapipe", "0.10.21"),
    ("sounddevice", "sounddevice", None),
]


def verifier_python() -> bool:
    version = sys.version_info[:2]
    texte = platform.python_version()
    if PYTHON_MIN <= version <= PYTHON_MAX:
        print(f"[OK]     Python {texte}")
        return True
    print(
        f"[ERREUR] Python {texte} : il faut une version entre "
        f"{PYTHON_MIN[0]}.{PYTHON_MIN[1]} et {PYTHON_MAX[0]}.{PYTHON_MAX[1]}."
    )
    return False


def verifier_environnement_virtuel() -> bool:
    if sys.prefix != sys.base_prefix:
        print(f"[OK]     Environnement virtuel actif : {sys.prefix}")
        return True
    print(
        "[ERREUR] Aucun environnement virtuel actif. "
        "Lance d'abord : source .venv/bin/activate"
    )
    return False


def verifier_module(nom_import: str, nom_affiche: str, attendue) -> bool:
    try:
        module = importlib.import_module(nom_import)
    except Exception as erreur:  # ImportError, mais aussi erreurs de chargement natif
        print(f"[ERREUR] {nom_affiche} : import impossible ({erreur})")
        return False

    version = getattr(module, "__version__", "inconnue")
    if attendue is not None and not version.startswith(attendue):
        print(f"[ERREUR] {nom_affiche} {version} : version attendue {attendue}")
        return False
    print(f"[OK]     {nom_affiche} {version}")
    return True


def verifier_detecteur_de_main() -> bool:
    """Le projet utilisera HandLandmarker (API « Tasks » de MediaPipe)."""
    try:
        from mediapipe.tasks.python import vision

        vision.HandLandmarker  # noqa: B018 - on vérifie seulement sa présence
    except Exception as erreur:
        print(f"[ERREUR] HandLandmarker introuvable dans mediapipe ({erreur})")
        return False
    print("[OK]     HandLandmarker disponible dans mediapipe")
    return True


def main() -> int:
    print("=== Machine ===")
    print(f"Système      : {platform.system()} {platform.mac_ver()[0] or platform.release()}")
    print(f"Architecture : {platform.machine()}")
    print(f"Processeur   : {platform.processor() or 'non indiqué'}")
    print()

    print("=== Vérifications ===")
    resultats = [verifier_python(), verifier_environnement_virtuel()]
    for nom_import, nom_affiche, attendue in MODULES:
        resultats.append(verifier_module(nom_import, nom_affiche, attendue))
    resultats.append(verifier_detecteur_de_main())

    nb_erreurs = resultats.count(False)
    print()
    if nb_erreurs == 0:
        print("Tout est bon : tu peux passer au test de la webcam (étape 2).")
        return 0
    print(f"{nb_erreurs} problème(s) à corriger avant de continuer.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
