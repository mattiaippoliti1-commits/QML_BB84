"""Rivelatori classici appresi dai dati.

Ogni modello riceve la matrice completa delle feature, sceglie da sé le
colonne che usa e dà un punteggio con decision_function (alto = sospetto).
"""
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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