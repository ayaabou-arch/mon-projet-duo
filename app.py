import os
import streamlit as st

# ---------------------------------------------------------------------
# 0) La page s'affiche tout de suite (avant les bibliothèques lourdes)
# ---------------------------------------------------------------------
st.set_page_config(page_title="Détection de l'insuffisance rénale",
                   page_icon="🩺", layout="wide")

st.title("🩺 Détection de l'insuffisance rénale chronique")
st.write("Prototype d'aide à la décision : saisissez les analyses d'un patient, "
         "puis cliquez sur **Prédire**.")

statut = st.empty()
statut.info("⏳ Étape 1/3 : chargement des bibliothèques "
            "(1 à 2 minutes la première fois, ne pas actualiser la page)...")
print("Étape 1/3 : chargement des bibliothèques...", flush=True)

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# Les fichiers sont cherchés dans le dossier où se trouve app.py
DOSSIER = os.path.dirname(os.path.abspath(__file__))
FICHIER = os.path.join(DOSSIER, "kidney_disease_noms_complets.xlsx")
CIBLE = "Classe (diagnostic)"

# Modèles enregistrés dans Colab (fichiers .joblib, PAS les .zip)
FICHIERS_MODELES = {
    "XGBoost": os.path.join(DOSSIER, "xgboost_model.joblib"),
    "Random Forest": os.path.join(DOSSIER, "rf_model.joblib"),
}

# Affichage en français des valeurs qui sont en anglais dans le dataset
LABELS = {
    "normal": "normal", "abnormal": "anormal",
    "present": "présent", "notpresent": "absent",
    "yes": "oui", "no": "non",
    "good": "bon", "poor": "faible",
}

# ---------------------------------------------------------------------
# 1) Vérification du fichier Excel
# ---------------------------------------------------------------------
if not os.path.exists(FICHIER):
    statut.empty()
    st.error("Le fichier **kidney_disease_noms_complets.xlsx** est introuvable "
             "dans le dossier de l'application.")
    st.write("Dossier de l'application :", DOSSIER)
    st.write("Fichiers présents :", sorted(os.listdir(DOSSIER)))
    st.stop()


# ---------------------------------------------------------------------
# 2) Chargement des données et des modèles (une seule fois)
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def charger():
    df = pd.read_excel(FICHIER, sheet_name="Dataset_Nettoye")
    y = (df[CIBLE] == "ckd").astype(int)        # 1 = malade, 0 = sain
    X = df.drop(columns=CIBLE)

    num_cols = list(X.select_dtypes("number").columns)
    cat_cols = list(X.select_dtypes(exclude="number").columns)

    def preparation():
        return ColumnTransformer([
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ])

    def nouveau_modele(nom):
        """Crée un modèle vierge (utilisé seulement si le fichier .joblib ne se charge pas)."""
        if nom == "XGBoost":
            clf = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1,
                                random_state=42, eval_metric="logloss")
        else:
            clf = RandomForestClassifier(n_estimators=200, random_state=42)
        return Pipeline([("prep", preparation()), ("model", clf)])

    # Même découpage que dans le notebook : 80 % train, 20 % test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    modeles, source, perf = {}, {}, []
    for nom, fichier in FICHIERS_MODELES.items():
        try:
            m = joblib.load(fichier)          # on charge le modèle enregistré dans Colab
            m.predict_proba(X_test)           # on vérifie qu'il fonctionne
            source[nom] = "fichier enregistré (" + os.path.basename(fichier) + ")"
        except Exception:
            # fichier absent ou version incompatible : on réentraîne le modèle
            m = nouveau_modele(nom).fit(X_train, y_train)
            source[nom] = "réentraîné au démarrage"
        modeles[nom] = m

        pred = m.predict(X_test)
        proba = m.predict_proba(X_test)[:, 1]
        fn = confusion_matrix(y_test, pred)[1, 0]
        perf.append({
            "Modèle": nom,
            "Accuracy": accuracy_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "Précision": precision_score(y_test, pred),
            "F1": f1_score(y_test, pred),
            "AUC": roc_auc_score(y_test, proba),
            "Faux négatifs": int(fn),
        })
    return X, y, num_cols, cat_cols, modeles, pd.DataFrame(perf).set_index("Modèle"), source


statut.info("⏳ Étape 2/3 : lecture de l'Excel et chargement des modèles "
            "(quelques secondes)...")
print("Étape 2/3 : chargement des données et des modèles...", flush=True)
try:
    X, y, num_cols, cat_cols, modeles, perf, source = charger()
except Exception as e:
    statut.empty()
    st.error(f"Erreur au chargement : {e}")
    st.stop()
statut.empty()
print("Étape 3/3 : application prête.", flush=True)


# ---------------------------------------------------------------------
# 3) Profils d'exemple : "patient sain typique" et "patient malade typique"
# ---------------------------------------------------------------------
def profil(classe):
    """Valeurs médianes (chiffres) et fréquentes (oui/non) d'un groupe de patients."""
    sous = X[y == classe]
    p = {}
    for c in num_cols:
        v = sous[c].median()
        p[c] = int(round(v)) if pd.api.types.is_integer_dtype(X[c]) else round(float(v), 2)
    for c in cat_cols:
        p[c] = sous[c].mode()[0]
    return p


def appliquer(p):
    for c, v in p.items():
        st.session_state["in_" + c] = v


# Au premier affichage, le formulaire contient un patient sain typique
if "initialise" not in st.session_state:
    appliquer(profil(0))
    st.session_state["initialise"] = True


# ---------------------------------------------------------------------
# 4) Interface
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("Réglages")
    choix = st.radio("Modèle à utiliser", ["XGBoost", "Random Forest", "Les deux"], index=2)
    st.divider()
    st.subheader("Remplir avec un exemple")
    st.button("Patient sain typique", on_click=appliquer, args=(profil(0),))
    st.button("Patient malade typique", on_click=appliquer, args=(profil(1),))
    st.divider()
    st.caption("Projet pédagogique. Ce n'est pas un diagnostic médical : "
               "consultez toujours un médecin.")

onglet_pred, onglet_perf, onglet_info = st.tabs(["Prédiction", "Performances", "À propos"])

with onglet_pred:
    st.subheader("Analyses chiffrées")
    col1, col2, col3 = st.columns(3)
    colonnes = [col1, col2, col3]
    for i, c in enumerate(num_cols):
        mini, maxi = X[c].min(), X[c].max()
        with colonnes[i % 3]:
            if pd.api.types.is_integer_dtype(X[c]):
                st.number_input(c, min_value=int(mini), max_value=int(maxi),
                                step=1, key="in_" + c)
            else:
                etendue = float(maxi - mini)
                st.number_input(c, min_value=float(mini), max_value=float(maxi),
                                step=round(etendue / 100, 4) or 0.01,
                                format="%.3f" if etendue < 1 else "%.1f",
                                key="in_" + c)

    st.subheader("Observations")
    col4, col5, col6 = st.columns(3)
    colonnes = [col4, col5, col6]
    for i, c in enumerate(cat_cols):
        with colonnes[i % 3]:
            st.selectbox(c, sorted(X[c].unique()),
                         format_func=lambda v: LABELS.get(v, v), key="in_" + c)

    if st.button("Prédire", type="primary"):
        patient = pd.DataFrame([{c: st.session_state["in_" + c] for c in X.columns}])[X.columns]
        noms = list(modeles) if choix == "Les deux" else [choix]
        resultats = st.columns(len(noms))
        for zone, nom in zip(resultats, noms):
            proba = float(modeles[nom].predict_proba(patient)[0, 1])
            with zone:
                st.markdown(f"**{nom}**")
                if proba >= 0.5:
                    st.error(f"⚠️ Risque d'insuffisance rénale chronique : {proba:.0%}")
                else:
                    st.success(f"✅ Pas d'insuffisance rénale détectée (risque : {proba:.0%})")
                st.progress(proba)

with onglet_perf:
    st.subheader("Performances sur le jeu de test (80 patients)")
    st.dataframe(perf.round(3), use_container_width=True)
    st.info("Source des modèles : " + " | ".join(f"{n} : {t}" for n, t in source.items()))
    st.write("**Fichiers de modèles trouvés dans le dossier :**")
    for nom, fichier in FICHIERS_MODELES.items():
        st.write(("✅ " if os.path.exists(fichier) else "❌ ") + os.path.basename(fichier))
    st.caption("Si un fichier est marqué ❌ : dézippez le .zip et copiez le fichier .joblib "
               "à côté de app.py (un .zip n'est pas lu par l'application). "
               "Dans ce cas le modèle est simplement réentraîné.")
    st.caption("Les modèles sont entraînés sur 320 patients et évalués sur 80 patients "
               "qu'ils n'ont jamais vus (même découpage que dans le notebook). "
               "Avec 80 patients, une seule erreur change l'accuracy de 1,25 %.")

with onglet_info:
    st.markdown(
        """
**Données** : dataset Chronic Kidney Disease (400 patients, 24 variables), nettoyé.

**Modèles** : XGBoost (200 arbres, profondeur 3) et Random Forest (200 arbres).

**Limites** :
- dataset petit, scores très élevés : les performances ne seraient pas forcément
  les mêmes sur de nouveaux patients ;
- valeurs manquantes remplacées avant le découpage train/test ;
- outil d'aide à la décision, pas un diagnostic médical.
"""
    )