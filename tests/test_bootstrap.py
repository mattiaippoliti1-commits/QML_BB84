import numpy as np
import pytest

from src.evaluate import bootstrap_appaiato, ic_t, valuta_su_test
from src.evaluate import bootstrap_appaiato, ic_t, valuta_su_test, verdetto

def punteggi_finti(seed=0, n=500):
    rng = np.random.default_rng(seed)
    return rng.normal(size=n), rng.normal(size=n), rng.normal(loc=2, size=n)


def test_valuta_su_test_a_mano():
    # Validation 1..10, FPR 20% -> soglia 8. Sul test: 1 H0 su 4 e 3 H1 su 4 la superano
    tpr, fpr = valuta_su_test(np.arange(1, 11), [1, 2, 3, 9], [7, 9, 10, 11], 0.20)
    assert (tpr, fpr) == (0.75, 0.25)


def test_stesso_metodo_differenza_sempre_zero():
    # Vale solo se gli indici sono gli stessi per tutti i metodi
    terna = punteggi_finti()
    ris = bootstrap_appaiato({"a": terna, "b": terna}, 0.05, n_boot=50)
    assert np.array_equal(ris["a"], ris["b"])


def test_trasformazione_monotona_non_cambia_nulla():
    # TPR e FPR dipendono solo dall'ordine dei punteggi
    terna = punteggi_finti()
    ris = bootstrap_appaiato({"a": terna, "b": [np.exp(g) for g in terna]}, 0.05, n_boot=50)
    assert ris["a"] == pytest.approx(ris["b"])


def test_riproducibile_con_lo_stesso_seed():
    p = {"a": punteggi_finti()}
    r1, r2, r3 = (bootstrap_appaiato(p, 0.05, n_boot=20, seed=s)["a"] for s in (1, 1, 2))
    assert np.array_equal(r1, r2)
    assert not np.array_equal(r1, r3)


def test_sessioni_diverse_rifiutate():
    a, b = punteggi_finti(n=500), punteggi_finti(n=400)
    with pytest.raises(ValueError):
        bootstrap_appaiato({"a": a, "b": b}, 0.05, n_boot=5)


def test_ic_t_a_mano():
    # media 2, deviazione 1, n = 3: margine = 4.3027 / sqrt(3) = 2.4841
    assert ic_t([1, 2, 3]) == pytest.approx((2, -0.4841, 4.4841), abs=1e-4)


def test_ic_t_una_sola_replica():
    with pytest.raises(ValueError):
        ic_t([0.1])

@pytest.mark.parametrize("basso, alto, atteso", [
    (0.10, 0.30, "migliore"),
    (0.01, 0.08, "migliore"),
    (-0.30, -0.10, "peggiore"),
    (-0.02, 0.03, "equivalenti"),
    (0.01, 0.03, "differenza reale ma trascurabile"),
    (-0.03, -0.01, "differenza reale ma trascurabile"),
    (-0.07, 0.02, "inconcludente"),
])
def test_verdetto_segue_il_piano(basso, alto, atteso):
    assert verdetto(basso, alto) == atteso