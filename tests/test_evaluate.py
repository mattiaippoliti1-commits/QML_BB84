import numpy as np
import pytest

from src.evaluate import calibra_soglia, tasso_allarmi
from src.evaluate import calibra_soglia, calibra_soglia_randomizzata, tasso_allarmi
from src.evaluate import metriche  

def test_caso_a_mano():
    # 10 punteggi, FPR 20% -> 2 falsi allarmi (9 e 10), soglia 8
    h0 = [3, 10, 1, 7, 5, 9, 2, 8, 4, 6]
    soglia = calibra_soglia(h0, 0.20)
    assert soglia == 8
    assert tasso_allarmi(h0, soglia) == 0.20


@pytest.mark.parametrize("fpr", [0.01, 0.05, 0.29])
def test_punteggi_continui_fpr_esatto(fpr):
    h0 = np.random.default_rng(0).normal(size=2000)
    assert tasso_allarmi(h0, calibra_soglia(h0, fpr)) == pytest.approx(fpr)


@pytest.mark.parametrize("fpr", [0.01, 0.05])
def test_punteggi_discreti_mai_sopra_il_target(fpr):
    h0 = np.random.default_rng(1).binomial(1000, 0.03, size=2000) / 1000
    soglia = calibra_soglia(h0, fpr)
    assert tasso_allarmi(h0, soglia) <= fpr
    # ed è la più bassa possibile: scendendo di un errore si sfora
    assert tasso_allarmi(h0, soglia - 0.001) > fpr


def test_valori_tutti_uguali_nessun_allarme():
    h0 = np.ones(100)
    assert tasso_allarmi(h0, calibra_soglia(h0, 0.05)) == 0.0


def test_fpr_su_dati_nuovi():
    rng = np.random.default_rng(2)
    soglia = calibra_soglia(rng.normal(size=20000), 0.05)
    assert tasso_allarmi(rng.normal(size=20000), soglia) == pytest.approx(0.05, abs=0.01)


@pytest.mark.parametrize(
    "h0, fpr",
    [([], 0.05), ([1.0, np.nan], 0.05), ([1.0, 2.0], 0.0), ([1.0, 2.0], 1.0)],
)
def test_input_non_validi(h0, fpr):
    with pytest.raises(ValueError):
        calibra_soglia(h0, fpr)


def test_randomizzata_a_mano():
    # 10 punteggi, FPR 20%: un solo valore sopra 7 (10%), tre pareggi a 7 (30%)
    # -> manca il 10%, quindi gamma = 0.10 / 0.30 = 1/3
    h0 = [1, 2, 3, 4, 5, 6, 7, 7, 7, 9]
    soglia, gamma = calibra_soglia_randomizzata(h0, 0.20)
    assert soglia == 7
    assert gamma == pytest.approx(1 / 3)


@pytest.mark.parametrize("fpr", [0.01, 0.05])
def test_randomizzata_fpr_esatto_con_punteggi_discreti(fpr):
    h0 = np.random.default_rng(1).binomial(1000, 0.03, size=2000) / 1000
    soglia, gamma = calibra_soglia_randomizzata(h0, fpr)
    assert 0 <= gamma <= 1
    assert tasso_allarmi(h0, soglia, gamma) == pytest.approx(fpr)


def test_randomizzata_non_cambia_nulla_con_punteggi_continui():
    h0 = np.random.default_rng(0).normal(size=2000)
    soglia, gamma = calibra_soglia_randomizzata(h0, 0.05)
    assert soglia == calibra_soglia(h0, 0.05)
    assert gamma == pytest.approx(0, abs=1e-9)


def test_randomizzata_punteggio_inutile_da_tpr_uguale_a_fpr():
    # Punteggio costante: nessuna informazione, quindi TPR = FPR
    soglia, gamma = calibra_soglia_randomizzata(np.ones(100), 0.05)
    assert tasso_allarmi(np.ones(100), soglia, gamma) == pytest.approx(0.05)


def test_metriche_separazione_perfetta_e_nulla():
    h0 = np.arange(100)
    assert metriche(h0, h0 + 1000) == pytest.approx([1, 1, 1])
    assert metriche(np.ones(100), np.ones(100)) == pytest.approx([0.01, 0.05, 0.5])