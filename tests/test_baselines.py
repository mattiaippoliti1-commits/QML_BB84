import numpy as np
import pytest

from src.baselines import COLONNE, crea_logistica
from src.dataset import carica_train_misto, etichetta_f
from src.features import NOMI_FEATURE
from sklearn.metrics import roc_auc_score
from src.baselines import COLONNE, GRIGLIA_RBF, cerca_svm_rbf, crea_logistica


VALORI_F = (0.05, 0.10, 0.20)


@pytest.fixture
def cartella(tmp_path):
    """Dataset finto: ogni gruppo è riempito con un numero che lo identifica."""
    (tmp_path / "rep0").mkdir()
    gruppi = {"h0_train": np.zeros((30, len(NOMI_FEATURE)))}
    for f in VALORI_F:
        gruppi[f"h1_{etichetta_f(f)}_train"] = np.full((30, len(NOMI_FEATURE)), f)
    np.savez(tmp_path / "rep0" / "prova.npz", **gruppi)
    return tmp_path


def test_train_misto_bilanciato(cartella):
    X, y = carica_train_misto(0, "prova", VALORI_F, 12, cartella)
    assert np.sum(y == 0) == np.sum(y == 1) == 12
    assert np.all(X[y == 0] == 0)
    for f in VALORI_F:
        assert np.sum(X[y == 1, 0] == f) == 4


def test_train_misto_input_non_validi(cartella):
    with pytest.raises(ValueError):
        carica_train_misto(0, "prova", VALORI_F, 10, cartella)   # 10 non divisibile per 3
    with pytest.raises(ValueError):
        carica_train_misto(0, "prova", VALORI_F, 33, cartella)   # solo 30 H0


def dati_separabili():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 200)
    X = rng.normal(size=(400, len(NOMI_FEATURE)))
    X[:, COLONNE[0]] += 3 * y
    return X, y


def test_logistica_punteggio_alto_per_h1():
    X, y = dati_separabili()
    punteggi = crea_logistica().fit(X, y).decision_function(X)
    assert punteggi[y == 1].mean() > punteggi[y == 0].mean()


def test_logistica_ignora_delta_zx():
    X, y = dati_separabili()
    modello = crea_logistica().fit(X, y)
    X2 = X.copy()
    X2[:, list(NOMI_FEATURE).index("delta_zx")] = 1000
    np.testing.assert_allclose(modello.decision_function(X), modello.decision_function(X2))


def test_standardizzazione_calcolata_solo_sul_train():
    X, y = dati_separabili()
    modello = crea_logistica().fit(X, y)
    scaler = modello[0].named_transformers_["scala"]
    np.testing.assert_allclose(scaler.mean_, X[:, COLONNE].mean(axis=0))
    modello.decision_function(X + 100)   # usare il modello non cambia lo scaler
    np.testing.assert_allclose(scaler.mean_, X[:, COLONNE].mean(axis=0))


def test_svm_rbf_impara_un_confine_non_lineare():
    # H1 lontano dal centro, H0 vicino: nessuna retta li separa
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, len(NOMI_FEATURE)))
    raggio = np.linalg.norm(X[:, COLONNE], axis=1)
    y = (raggio > np.median(raggio)).astype(int)
    train, val = slice(0, 200), slice(200, 300)

    svm = cerca_svm_rbf(X[train], y[train])
    logistica = crea_logistica().fit(X[train], y[train])
    assert roc_auc_score(y[val], svm.decision_function(X[val])) > 0.9
    assert roc_auc_score(y[val], logistica.decision_function(X[val])) < 0.7


def test_svm_rbf_riproducibile_e_dentro_la_griglia():
    X, y = dati_separabili()
    a, b = cerca_svm_rbf(X, y), cerca_svm_rbf(X, y)
    assert a.best_params_ == b.best_params_
    for nome, valore in a.best_params_.items():
        assert valore in GRIGLIA_RBF[nome]