"""Rivelatori classici appresi dai dati.

Ogni modello riceve la matrice completa delle feature, sceglie da sé le
colonne che usa e dà un punteggio con decision_function (alto = sospetto).
"""
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.svm import SVC
from src.features import FEATURE_MODELLI, NOMI_FEATURE

COLONNE = [list(NOMI_FEATURE).index(nome) for nome in FEATURE_MODELLI]


def preprocessore():
    """Tiene solo le feature dei modelli e le porta a media 0 e deviazione 1."""
    return ColumnTransformer([("scala", StandardScaler(), COLONNE)])


# def crea_logistica(C=1.0):
#     """Regressione logistica: punteggio = combinazione lineare delle feature."""
#     return make_pipeline(preprocessore(), LogisticRegression(C=C))

def crea_logistica(alpha=1.0):
    """Regressione logistica: punteggio = combinazione lineare delle feature.

    alpha è la forza della regolarizzazione: più è alto, più i pesi restano piccoli.
    """
    return make_pipeline(preprocessore(), LogisticRegression(alpha=alpha))


# Griglia degli iperparametri della SVM: passi di un fattore 10 (C) e circa 3 (gamma)
GRIGLIA_RBF = {
    "svc__C": [0.1, 1, 10, 100],
    "svc__gamma": [0.01, 0.03, 0.1, 0.3, 1.0],
}


def cerca_svm_rbf(X, y, seed=0):
    """SVM RBF con C e gamma scelti in 5-fold CV sul train (criterio: AUC).

    Restituisce la GridSearchCV già addestrata: best_params_ contiene la
    scelta, decision_function usa il modello riaddestrato su tutto il train.
    """
    pipeline = make_pipeline(preprocessore(), SVC(kernel="rbf"))
    fold = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    ricerca = GridSearchCV(pipeline, GRIGLIA_RBF, scoring="roc_auc", cv=fold)
    return ricerca.fit(X, y)


def punteggio_qber(X):
    """Rivelatore classico: il punteggio è il QBER stesso, senza addestramento."""
    return X[:, list(NOMI_FEATURE).index("qber")]


def addestra_baseline(X, y):
    """Addestra le tre baseline e restituisce {nome: funzione punteggio}."""
    return {
        "qber": punteggio_qber,
        "logistica": crea_logistica().fit(X, y).decision_function,
        "rbf": cerca_svm_rbf(X, y).decision_function,
    }