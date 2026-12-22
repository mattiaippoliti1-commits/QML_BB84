import numpy as np
import pytest

from src.baselines import COLONNE, crea_logistica
from src.dataset import carica_train_misto, etichetta_f
from src.features import NOMI_FEATURE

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