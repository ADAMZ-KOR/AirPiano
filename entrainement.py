"""Air Piano - Étape 8b : entraînement et comparaison des méthodes de décision.

À partir des sessions enregistrées par collecte.py (dossier « donnees »),
ce script :

1. mesure la méthode par SEUILS seule ;
2. entraîne un classifieur léger et l'évalue sur des sessions qu'il n'a
   jamais vues (validation croisée par condition d'enregistrement) ;
3. compare les deux, en nombre d'événements : pincements détectés,
   manqués, en trop, déclenchements involontaires ;
4. entraîne le modèle final sur toutes les sessions et l'enregistre dans
   modele_pincement.json (utilisé par air_piano.py --decision mixte) ;
5. écrit le détail dans resultats_entrainement.txt, pour le rapport.

Lancement (environnement virtuel activé, scikit-learn installé) :
    python entrainement.py

Comment les exemples sont étiquetés
- Sessions « pieges » : aucune image n'est un pincement volontaire (étiquette 0).
- Sessions « pincements » : un pincement a été demandé dans chaque créneau
  de 2 secondes. Dans chaque créneau, on repère le creux de la mesure
  pouce-index : les images du creux sont étiquetées 1, celles où la main
  est nettement ouverte 0, et les images de transition sont écartées.
  Les bornes sont RELATIVES au créneau (35 % et 65 % de l'écart entre le
  creux et la main ouverte), pas le seuil fixe de l'application.

Limite à garder en tête : les exemples positifs sont repérés grâce à la
même mesure que celle des seuils. Le classifieur apprend donc surtout à
distinguer un vrai pincement d'un geste qui lui ressemble ; il ne peut
pas retrouver un pincement que la mesure n'a pas vu.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from caracteristiques import NOMS, caracteristiques_session, charger_session
from classifieur import ClassifieurPincement
from pincement import DetecteurPincement

DOSSIER = Path(__file__).resolve().parent
DOSSIER_DONNEES = DOSSIER / "donnees"
FICHIER_MODELE = DOSSIER / "modele_pincement.json"
FICHIER_RESULTATS = DOSSIER / "resultats_entrainement.txt"
SEUIL_IA = 0.5   # probabilité au-dessus de laquelle le classifieur accepte un déclenchement


# ---------------------------------------------------------------- données

def lire_conditions() -> dict:
    """Associe chaque fichier de session à sa condition (le texte donné avec --note)."""
    conditions = {}
    fiche = DOSSIER_DONNEES / "sessions.txt"
    if fiche.exists():
        for ligne in fiche.read_text(encoding="utf-8").splitlines():
            morceaux = [m.strip() for m in ligne.split("|")]
            if len(morceaux) >= 6:
                conditions[morceaux[0]] = morceaux[5] or "sans note"
    return conditions


def charger_sessions() -> list:
    conditions = lire_conditions()
    sessions = []
    for chemin in sorted(DOSSIER_DONNEES.glob("session_*.csv")):
        if "interrompue" in chemin.name:
            continue
        session = charger_session(chemin)
        if session["type"] not in ("pincements", "pieges") or len(session["t"]) == 0:
            continue
        session["condition"] = conditions.get(chemin.name, "sans note")
        session["X"] = caracteristiques_session(session)
        session["y"] = etiqueter(session)
        sessions.append(session)
    return sessions


def etiqueter(session: dict) -> np.ndarray:
    """Étiquette de chaque image : 1 = pincement volontaire, 0 = autre, -1 = écartée."""
    y = np.full(len(session["t"]), -1)
    mesure = session["mesure"]
    utiles = (session["main"] == 1) & (session["creneau"] >= 0)
    if session["type"] == "pieges":
        y[utiles] = 0
        return y

    for creneau in range(session["creneau"].max() + 1):
        indices = np.flatnonzero((session["creneau"] == creneau) & (session["main"] == 1))
        if len(indices) < 5:
            continue
        valeurs = mesure[indices]
        creux, ouverte = np.nanmin(valeurs), np.nanpercentile(valeurs, 90)
        if ouverte - creux < 0.25:
            continue   # aucun pincement identifiable dans ce créneau : on ne l'utilise pas
        seuil_bas = creux + 0.35 * (ouverte - creux)
        seuil_haut = creux + 0.65 * (ouverte - creux)
        y[indices[valeurs > seuil_haut]] = 0

        # Images contiguës autour du creux, tant que la mesure reste basse.
        centre = indices[np.nanargmin(valeurs)]
        debut = fin = centre
        while debut - 1 >= indices[0] and session["main"][debut - 1] and mesure[debut - 1] < seuil_bas:
            debut -= 1
        while fin + 1 <= indices[-1] and session["main"][fin + 1] and mesure[fin + 1] < seuil_bas:
            fin += 1
        y[debut:fin + 1] = 1
    return y


# ------------------------------------------------------------- évaluation

def declenchements_seuils(session: dict) -> np.ndarray:
    """Rejoue la machine à états de l'application sur une session. Renvoie les images de déclenchement."""
    detecteur = DetecteurPincement()
    images = []
    for i, (instant, mesure, presente) in enumerate(
            zip(session["t"], session["mesure"], session["main"])):
        valeur = None if (not presente or np.isnan(mesure)) else float(mesure)
        if detecteur.mettre_a_jour(valeur, float(instant)):
            images.append(i)
    images = np.array(images, dtype=int)
    return images[session["creneau"][images] >= 0] if len(images) else images   # hors préparation


def compter(session: dict, images: np.ndarray) -> dict:
    """Compte les événements d'une session.

    Session pincements : un créneau avec au moins un déclenchement est « détecté »,
    sans déclenchement « manqué » ; les déclenchements supplémentaires sont « en trop ».
    Session pièges : tout déclenchement est « involontaire ».
    """
    creneaux = session["creneau"][images] if len(images) else np.array([], dtype=int)
    if session["type"] == "pincements":
        nb = int(session["creneau"].max()) + 1
        par_creneau = np.array([(creneaux == k).sum() for k in range(nb)])
        return {"demandes": nb, "detectes": int((par_creneau >= 1).sum()),
                "manques": int((par_creneau == 0).sum()),
                "en_trop": int(np.maximum(par_creneau - 1, 0).sum()), "involontaires": 0}
    return {"demandes": 0, "detectes": 0, "manques": 0, "en_trop": 0,
            "involontaires": int(len(creneaux))}


def additionner(bilans: list) -> dict:
    return {cle: sum(b[cle] for b in bilans) for cle in bilans[0]}


def causes_des_manques(session: dict, images: np.ndarray) -> list:
    """Pour chaque pincement manqué, dit si c'est le suivi de la main ou la décision qui est en cause."""
    causes = []
    creneaux = session["creneau"][images] if len(images) else np.array([], dtype=int)
    for creneau in range(int(session["creneau"].max()) + 1):
        if (creneaux == creneau).any():
            continue
        dans = session["creneau"] == creneau
        presence = session["main"][dans].mean()
        valeurs = session["mesure"][dans]
        creux = np.nanmin(valeurs) if np.isfinite(valeurs).any() else float("nan")
        if presence < 0.7:
            cause = "suivi : main non détectée pendant plus de 30 % du créneau"
        elif not creux < DetecteurPincement().seuil_fermeture:
            cause = "mesure : jamais sous le seuil de fermeture"
        else:
            cause = "décision : sous le seuil mais non déclenché (non réarmé ou décalé)"
        causes.append((creneau + 1, presence, creux, cause))
    return causes


# ------------------------------------------------------------ classifieurs

def donnees_etiquetees(sessions: list):
    X = np.vstack([s["X"][s["y"] >= 0] for s in sessions])
    y = np.concatenate([s["y"][s["y"] >= 0] for s in sessions])
    return X, y


def fabriques_de_modeles() -> dict:
    """Les modèles comparés. La régression logistique est celle qui est gardée pour l'application."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "régression logistique": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")),
        "forêt aléatoire": lambda: RandomForestClassifier(
            n_estimators=100, max_depth=6, min_samples_leaf=5, class_weight="balanced",
            random_state=0),
        "gradient boosting": lambda: HistGradientBoostingClassifier(
            max_depth=4, max_iter=150, learning_rate=0.1, class_weight="balanced", random_state=0),
    }


def evaluer_mixte(sessions: list, fabrique, seuil: float) -> tuple:
    """Seuils + accord du classifieur, en validation croisée : chaque condition est tenue à
    l'écart à tour de rôle, le modèle est entraîné sur les autres."""
    conditions = sorted({s["condition"] for s in sessions})
    bilans = {}
    for condition in conditions:
        entrainement = [s for s in sessions if s["condition"] != condition]
        test = [s for s in sessions if s["condition"] == condition]
        X, y = donnees_etiquetees(entrainement)
        if len(np.unique(y)) < 2:
            continue
        modele = fabrique().fit(X, y)
        for session in test:
            images = declenchements_seuils(session)
            if len(images):
                probabilites = modele.predict_proba(session["X"][images])[:, 1]
                images = images[probabilites > seuil]
            bilans[session["nom"]] = compter(session, images)
    return additionner(list(bilans.values())), bilans


def predictions_hors_echantillon(sessions: list, fabrique) -> tuple:
    """Probabilités du classifieur image par image, chaque condition étant prédite par un
    modèle qui ne l'a pas vue. Renvoie (étiquettes, probabilités)."""
    etiquettes, probabilites = [], []
    for condition in sorted({s["condition"] for s in sessions}):
        entrainement = [s for s in sessions if s["condition"] != condition]
        test = [s for s in sessions if s["condition"] == condition]
        X, y = donnees_etiquetees(entrainement)
        if len(np.unique(y)) < 2:
            continue
        modele = fabrique().fit(X, y)
        X_test, y_test = donnees_etiquetees(test)
        etiquettes.append(y_test)
        probabilites.append(modele.predict_proba(X_test)[:, 1])
    return np.concatenate(etiquettes), np.concatenate(probabilites)


def precision_rappel_f1(vp: int, fp: int, fn: int) -> tuple:
    precision = vp / (vp + fp) if vp + fp else float("nan")
    rappel = vp / (vp + fn) if vp + fn else float("nan")
    f1 = 2 * precision * rappel / (precision + rappel) if precision + rappel else float("nan")
    return precision, rappel, f1


# ------------------------------------------------------------------ script

def main() -> int:
    try:
        import sklearn
    except ImportError:
        print("scikit-learn n'est pas installé. Lance : pip install -r requirements.txt")
        return 1

    sessions = charger_sessions()
    types = {s["type"] for s in sessions}
    conditions = sorted({s["condition"] for s in sessions})
    if types != {"pincements", "pieges"}:
        print("Il faut au moins une session « pincements » et une session « pieges » dans donnees/.")
        return 1
    if len(conditions) < 2:
        print("Il faut au moins deux conditions différentes (option --note de collecte.py) "
              "pour évaluer le modèle sur des sessions qu'il n'a pas vues.")
        return 1

    lignes = []

    def ecrire(texte: str = "") -> None:
        print(texte)
        lignes.append(texte)

    ecrire(f"Air Piano - entraînement du {datetime.now():%d/%m/%Y %H:%M} "
           f"(scikit-learn {sklearn.__version__})")
    ecrire()
    ecrire("== Sessions utilisées ==")
    for s in sessions:
        ecrire(f"  {s['nom']:<42} {s['type']:<11} condition « {s['condition']} » : "
               f"{len(s['t'])} images, main détectée {100 * s['main'].mean():.0f} %, "
               f"{int((s['y'] == 1).sum())} images positives, {int((s['y'] == 0).sum())} négatives")
    # Durée totale des gestes pièges (hors préparation), en minutes.
    minutes_pieges = sum(float(np.ptp(s["t"][s["creneau"] >= 0]))
                         for s in sessions if s["type"] == "pieges") / 60.0

    # --- 1. Méthode par seuils seule ---
    ecrire()
    ecrire("== 1. Méthode par seuils seule ==")
    bilans_seuils = {}
    for s in sessions:
        images = declenchements_seuils(s)
        bilans_seuils[s["nom"]] = b = compter(s, images)
        if s["type"] == "pincements":
            ecrire(f"  {s['condition']:<16} pincements : {b['detectes']}/{b['demandes']} détectés, "
                   f"{b['manques']} manqués, {b['en_trop']} en trop")
            for creneau, presence, creux, cause in causes_des_manques(s, images):
                ecrire(f"      créneau {creneau:>2} manqué (main {100 * presence:3.0f} %, "
                       f"mesure minimale {creux:.2f}) -> {cause}")
        else:
            ecrire(f"  {s['condition']:<16} pièges     : {b['involontaires']} déclenchements involontaires")
    total_seuils = additionner(list(bilans_seuils.values()))

    # --- 2. Seuils + classifieur, en validation croisée ---
    ecrire()
    ecrire(f"== 2. Seuils + accord du classifieur (probabilité > {SEUIL_IA}) ==")
    ecrire(f"Validation croisée : {len(conditions)} conditions, chacune tenue à l'écart à son tour.")
    totaux = {"seuils seuls": total_seuils}
    for nom, fabrique in fabriques_de_modeles().items():
        totaux[f"seuils + {nom}"], _ = evaluer_mixte(sessions, fabrique, SEUIL_IA)

    ecrire()
    ecrire(f"  {'méthode':<34} {'détectés':>9} {'manqués':>8} {'en trop':>8} {'involontaires':>14}")
    for nom, t in totaux.items():
        ecrire(f"  {nom:<34} {t['detectes']:>5}/{t['demandes']:<3} {t['manques']:>8} "
               f"{t['en_trop']:>8} {t['involontaires']:>14}")
    ecrire(f"  (pièges : {minutes_pieges:.1f} minutes de gestes au total)")

    # Les mêmes résultats avec le vocabulaire du cours. Un « événement » est une note.
    # VP : pincement demandé et joué. FN : pincement demandé et manqué.
    # FP : note jouée sans pincement demandé (pendant un piège, ou note en trop).
    # Il n'y a pas de vrais négatifs à compter : un « non-événement » n'est pas dénombrable.
    ecrire()
    ecrire("  En précision / rappel / F1 (par événement) :")
    ecrire(f"  {'méthode':<34} {'VP':>4} {'FP':>4} {'FN':>4} {'précision':>10} {'rappel':>8} {'F1':>6}")
    for nom, t in totaux.items():
        vp, fp, fn = t["detectes"], t["involontaires"] + t["en_trop"], t["manques"]
        precision, rappel, f1 = precision_rappel_f1(vp, fp, fn)
        ecrire(f"  {nom:<34} {vp:>4} {fp:>4} {fn:>4} {precision:>10.2f} {rappel:>8.2f} {f1:>6.2f}")

    ecrire()
    ecrire("  Régression logistique selon le seuil de probabilité :")
    fabrique_rl = fabriques_de_modeles()["régression logistique"]
    for seuil in (0.3, 0.5, 0.7, 0.9):
        t, _ = evaluer_mixte(sessions, fabrique_rl, seuil)
        ecrire(f"    p > {seuil:.1f} : {t['detectes']}/{t['demandes']} détectés, "
               f"{t['involontaires']} involontaires")

    # Matrice de confusion image par image (comme dans le notebook du cours), hors échantillon.
    y_vrai, proba = predictions_hors_echantillon(sessions, fabrique_rl)
    y_predit = (proba > SEUIL_IA).astype(int)
    vn = int(((y_vrai == 0) & (y_predit == 0)).sum())
    fp = int(((y_vrai == 0) & (y_predit == 1)).sum())
    fn = int(((y_vrai == 1) & (y_predit == 0)).sum())
    vp = int(((y_vrai == 1) & (y_predit == 1)).sum())
    precision, rappel, f1 = precision_rappel_f1(vp, fp, fn)
    ecrire()
    ecrire(f"  Régression logistique, image par image, hors échantillon (seuil {SEUIL_IA}) :")
    ecrire("    matrice de confusion      prédit 0   prédit 1")
    ecrire(f"    réel 0 (autre)           {vn:>9} {fp:>10}")
    ecrire(f"    réel 1 (pincement)       {fn:>9} {vp:>10}")
    ecrire(f"    précision {precision:.2f}, rappel {rappel:.2f}, F1 {f1:.2f}, "
           f"exactitude {(vp + vn) / len(y_vrai):.3f}")
    ecrire(f"    (classes déséquilibrées : {int((y_vrai == 1).sum())} images positives sur "
           f"{len(y_vrai)} ; l'exactitude seule serait trompeuse)")

    # --- 3. Modèle final : régression logistique sur toutes les sessions ---
    X, y = donnees_etiquetees(sessions)
    pipeline = fabrique_rl().fit(X, y)
    normalisation, regression = pipeline[0], pipeline[-1]
    modele = {
        "type": "regression_logistique",
        "date": datetime.now().isoformat(timespec="seconds"),
        "caracteristiques": NOMS,
        "moyennes": normalisation.mean_.tolist(),
        "ecarts": normalisation.scale_.tolist(),
        "poids": regression.coef_[0].tolist(),
        "biais": float(regression.intercept_[0]),
        "seuil": SEUIL_IA,
        "nb_images_positives": int((y == 1).sum()),
        "nb_images_negatives": int((y == 0).sum()),
    }
    FICHIER_MODELE.write_text(json.dumps(modele, indent=2), encoding="utf-8")

    # Vérification : le calcul NumPy de l'application donne-t-il la même chose que scikit-learn ?
    classifieur = ClassifieurPincement.charger(FICHIER_MODELE)
    attendu = pipeline.predict_proba(X[:200])[:, 1]
    obtenu = np.array([classifieur.probabilite(x) for x in X[:200]])
    ecart_max = float(np.max(np.abs(attendu - obtenu)))

    ecrire()
    ecrire("== 3. Modèle final (régression logistique, toutes les sessions) ==")
    ecrire(f"  {int((y == 1).sum())} images positives, {int((y == 0).sum())} images négatives")
    ecrire("  Poids des caractéristiques centrées-réduites (les plus influentes d'abord) :")
    for j in np.argsort(-np.abs(regression.coef_[0])):
        ecrire(f"    {NOMS[j]:<26} {regression.coef_[0][j]:+.2f}")
    ecrire(f"  Écart maximal entre scikit-learn et le calcul de l'application : {ecart_max:.2e}")
    ecrire(f"  Modèle enregistré : {FICHIER_MODELE.name}")

    FICHIER_RESULTATS.write_text("\n".join(lignes) + "\n", encoding="utf-8")
    print(f"\nRésultats enregistrés dans {FICHIER_RESULTATS.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
