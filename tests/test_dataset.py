import numpy as np
import pytest

from src.dataset import chiave_seed, genera_gruppo
from src.features import NOMI_FEATURE
from src.scenari import carica_config, costruisci_canale


# --- chiave_seed ---------------------------------------------------------

def test_chiave_deterministica():
    assert chiave_seed(0, "ge_fisso", "train", 1, 0.05) == chiave_seed(0, "ge_fisso", "train", 1, 0.05)


def test_chiavi_diverse_per_ogni_coordinata():
    base = chiave_seed(0, "ge_fisso", "train", 1, 0.05)
    varianti = [
        chiave_seed(1, "ge_fisso", "train", 1, 0.05),       # replica
        chiave_seed(0, "iid_fisso", "train", 1, 0.05),      # rumore
        chiave_seed(0, "ge_fisso", "val", 1, 0.05),         # split
        chiave_seed(0, "ge_fisso", "train", 1, 0.10),       # f
        chiave_seed(0, "ge_fisso", "train", 0),             # classe
    ]
    for v in varianti:
        assert v != base


def test_h0_non_accetta_f():
    with pytest.raises(ValueError):
        chiave_seed(0, "ge_fisso", "train", 0, 0.05)


def test_h1_richiede_f():
    with pytest.raises(ValueError):
        chiave_seed(0, "ge_fisso", "train", 1)
    with pytest.raises(ValueError):
        chiave_seed(0, "ge_fisso", "train", 1, 0.0)


def test_split_sconosciuto():
    with pytest.raises(ValueError):
        chiave_seed(0, "ge_fisso", "validation", 0)


# --- genera_gruppo -------------------------------------------------------
# Sessioni piccole (N = 400, n_pub = 100) per tenere i test veloci:
# bastano 10 finestre per la dispersione (w = 10) e 2 per il fondo (w = 50).

@pytest.fixture
def canale_ge():
    return costruisci_canale("ge_fisso", cfg=carica_config("configs/scenarios.yaml"))


def test_gruppo_forma(canale_ge):
    X = genera_gruppo(5, 400, 100, 0.05, canale_ge, chiave_seed(0, "ge_fisso", "train", 1, 0.05))
    assert X.shape == (5, len(NOMI_FEATURE))
    assert np.all(np.isfinite(X))


def test_gruppo_riproducibile(canale_ge):
    k = chiave_seed(0, "ge_fisso", "train", 0)
    X1 = genera_gruppo(5, 400, 100, 0.0, canale_ge, k)
    X2 = genera_gruppo(5, 400, 100, 0.0, canale_ge, k)
    np.testing.assert_array_equal(X1, X2)


def test_split_diversi_danno_dati_diversi(canale_ge):
    Xtr = genera_gruppo(5, 400, 100, 0.0, canale_ge, chiave_seed(0, "ge_fisso", "train", 0))
    Xva = genera_gruppo(5, 400, 100, 0.0, canale_ge, chiave_seed(0, "ge_fisso", "val", 0))
    assert not np.array_equal(Xtr, Xva)



from src.dataset import carica, etichetta_f


def test_etichetta_f():
    assert etichetta_f(0.05) == "f0500"
    assert etichetta_f(0.1) == etichetta_f(0.10) == "f1000"


@pytest.fixture
def cartella_finta(tmp_path):
    # 3 sessioni H0 e 2 H1 per split, 4 feature; valori riconoscibili
    cart = tmp_path / "rep0"
    cart.mkdir()
    np.savez(cart / "ge_fisso.npz",
             h0_val=np.zeros((3, 4)), h1_f0500_val=np.ones((2, 4)),
             h0_test=np.zeros((3, 4)), h1_f0500_test=np.ones((2, 4)))
    return tmp_path


def test_carica_forma_ed_etichette(cartella_finta):
    X, y = carica(0, "ge_fisso", 0.05, "val", cartella=cartella_finta)
    assert X.shape == (5, 4)
    assert y.tolist() == [0, 0, 0, 1, 1]
    assert np.all(X[y == 1] == 1)   # le righe H1 sono davvero quelle di H1


def test_test_set_bloccato(cartella_finta):
    with pytest.raises(PermissionError):
        carica(0, "ge_fisso", 0.05, "test", cartella=cartella_finta)


def test_test_set_sbloccato(cartella_finta):
    X, y = carica(0, "ge_fisso", 0.05, "test", cartella=cartella_finta, consenti_test=True)
    assert X.shape == (5, 4)