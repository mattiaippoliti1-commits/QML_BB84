import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from src.qml import COPPIE, gram, stati

from sklearn.svm import SVC

from src.qml import (COPPIE, GRIGLIA_QUANTUM, SVMQuantistica, cerca_svm_quantum,
                     gram, stati)

OPZIONI = [(1, False), (1, True), (2, False), (2, True)]


@pytest.fixture
def X():
    return np.random.default_rng(24).normal(size=(40, 3))


def stato_qiskit(x, s, ripetizioni, entanglement):
    """Riferimento indipendente: il circuito porta per porta."""
    a = s * x
    qc = QuantumCircuit(3)
    for _ in range(ripetizioni):
        for i in range(3):
            qc.h(i)
            qc.p(2 * a[i], i)
        if entanglement:
            for i, j in COPPIE:
                qc.cx(i, j)
                qc.p(2 * a[i] * a[j], j)
                qc.cx(i, j)
    return Statevector(qc).data


@pytest.mark.parametrize("rip, ent", OPZIONI)
def test_stati_uguali_a_qiskit(X, rip, ent):
    attesi = np.array([stato_qiskit(x, 0.7, rip, ent) for x in X])
    np.testing.assert_allclose(stati(X, 0.7, rip, ent), attesi, atol=1e-12)


@pytest.mark.parametrize("rip, ent", OPZIONI)
def test_gram_valida(X, rip, ent):
    K = gram(X, X, 0.7, rip, ent)
    np.testing.assert_allclose(np.diag(K), 1, atol=1e-12)
    np.testing.assert_allclose(K, K.T, atol=1e-12)
    assert K.min() >= 0 and K.max() <= 1 + 1e-12
    # Un kernel valido non ha autovalori negativi (a meno dell'arrotondamento)
    assert np.linalg.eigvalsh(K).min() > -1e-10


def test_una_ripetizione_senza_entanglement_e_prodotto_di_cos2(X):
    s = 0.7
    attesa = np.prod(np.cos(s * (X[:, None] - X[None])) ** 2, axis=2)
    np.testing.assert_allclose(gram(X, X, s, 1, False), attesa, atol=1e-12)


def test_gram_rettangolare_righe_e_colonne(X):
    # Righe = primo argomento, colonne = secondo: è la forma che vuole SVC
    K = gram(X, X, 0.7)
    np.testing.assert_allclose(gram(X[:5], X[5:], 0.7), K[:5, 5:], atol=1e-12)


def test_scala_zero_da_kernel_costante(X):
    np.testing.assert_allclose(gram(X, X, 0.0), 1, atol=1e-12)


def test_entanglement_cambia_il_kernel(X):
    differenza = gram(X, X, 0.7) - gram(X, X, 0.7, entanglement=False)
    assert np.abs(differenza).max() > 0.1


def test_numero_di_feature_sbagliato():
    with pytest.raises(ValueError):
        stati(np.zeros((10, 4)), 0.5)


@pytest.fixture
def dati():
    """Due classi con centri diversi, 4 colonne come i file .npz."""
    rng = np.random.default_rng(26)
    X = np.vstack([rng.normal(0, 1, (60, 4)), rng.normal(1.5, 1, (60, 4))])
    return X, np.repeat([0, 1], 60)


def test_svm_uguale_a_svc_con_kernel_calcolato_a_mano(dati):
    X, y = dati
    X = X[:, :3]
    modello = SVMQuantistica(C=10, s=0.3).fit(X[::2], y[::2])
    riferimento = SVC(C=10, kernel=lambda A, B: gram(A, B, 0.3)).fit(X[::2], y[::2])
    np.testing.assert_allclose(modello.decision_function(X[1::2]),
                               riferimento.decision_function(X[1::2]), atol=1e-8)


def test_punteggio_alto_significa_sospetto(dati):
    X, y = dati
    s = cerca_svm_quantum(X, y).decision_function(X)
    assert s[y == 1].mean() > s[y == 0].mean()


def test_ricerca_usa_la_griglia_e_passa_entanglement(dati):
    X, y = dati
    ricerca = cerca_svm_quantum(X, y, entanglement=False)
    assert len(ricerca.cv_results_["params"]) == 20
    assert ricerca.best_params_["svmquantistica__s"] in GRIGLIA_QUANTUM["svmquantistica__s"]
    assert ricerca.best_estimator_[-1].entanglement is False


def test_delta_zx_non_viene_usata(dati):
    X, y = dati
    modello = cerca_svm_quantum(X, y)
    X2 = X.copy()
    X2[:, 1] = 1000          # colonna delta_zx: controllo negativo
    np.testing.assert_allclose(modello.decision_function(X2), modello.decision_function(X))