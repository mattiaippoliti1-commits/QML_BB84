import numpy as np
import pytest

from src.features import ordina_per_posizione, qber, qber_per_base


from src.features import (ordina_per_posizione, qber, qber_per_base,
                          conteggi_finestre, indice_dispersione, qber_fondo)

def test_ordinamento_per_posizione():
    # Bit pubblici arrivati "in disordine": il primo nel tempo è in posizione 1
    posizioni = [5, 1, 3]
    errori = [1, 0, 0]
    basi = [0, 1, 1]
    e, b = ordina_per_posizione(posizioni, errori, basi)
    assert e.tolist() == [False, False, True]
    assert b.tolist() == [1, 1, 0]



from types import SimpleNamespace
from src.features import estrai_feature, NOMI_FEATURE


def test_estrai_feature_forma():
    rng = np.random.default_rng(0)
    pub = SimpleNamespace(pos=np.arange(1000),
                          basi=rng.integers(0, 2, 1000),
                          errori=rng.random(1000) < 0.05)
    x = estrai_feature(pub)
    assert x.shape == (len(NOMI_FEATURE),)
    assert x[0] == pytest.approx(pub.errori.mean())   # prima colonna = QBER
    assert np.all(np.isfinite(x))



    

def test_ordinamento_lunghezze_diverse():
    with pytest.raises(ValueError):
        ordina_per_posizione([1, 2], [0, 1, 0], [0, 0, 1])


def test_qber_valori_noti():
    assert qber([0, 0, 0, 0]) == 0.0
    assert qber([1, 1, 1, 1]) == 1.0
    assert qber([0, 1, 0, 1]) == 0.5


def test_qber_vuoto():
    with pytest.raises(ValueError):
        qber([])


def test_qber_per_base_valori_noti():
    # Base Z: errori [1, 0] -> 0.5 ; base X: errori [0, 0, 0] -> 0.0
    errori = [1, 0, 0, 0, 0]
    basi = [0, 1, 0, 1, 1]
    qz, qx = qber_per_base(errori, basi)
    assert qz == 0.5
    assert qx == 0.0


def test_qber_per_base_mancante():
    qz, qx = qber_per_base([1, 0], [0, 0])
    assert qz == 0.5
    assert np.isnan(qx)


def test_conteggi_finestre_valori_noti():
    # w = 2: [1,0] [0,1] [1,1] [0,0] [0,0] ; l'ultimo bit (1) viene scartato
    errori = [1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1]
    assert conteggi_finestre(errori, w=2).tolist() == [1, 1, 2, 0, 0]


def test_conteggi_finestre_troppo_corta():
    with pytest.raises(ValueError):
        conteggi_finestre([0, 1, 0], w=2)   # una sola finestra completa


def _una_raffica():
    # 100 bit, tutti i 10 errori concentrati nella prima finestra
    e = np.zeros(100, dtype=bool)
    e[:10] = True
    return e


def _un_errore_per_finestra():
    # 100 bit, esattamente un errore in ogni finestra da 10
    e = np.zeros(100, dtype=bool)
    e[::10] = True
    return e


def test_dispersione_raffica():
    # k = [10, 0, ..., 0], p = 0.1
    # s² = (81 + 9·1) / 9 = 10 ; atteso i.i.d. = 10·0.1·0.9 = 0.9 ; D = 100/9
    assert indice_dispersione(_una_raffica(), w=10) == pytest.approx(100 / 9)


def test_dispersione_errori_regolari():
    # conteggi tutti uguali -> varianza nulla -> D = 0 (più regolare dell'i.i.d.)
    assert indice_dispersione(_un_errore_per_finestra(), w=10) == 0.0


def test_dispersione_senza_errori():
    assert indice_dispersione(np.zeros(100, dtype=bool), w=10) == 1.0


def test_dispersione_iid_media_uno():
    # Con errori i.i.d. la media di D deve essere ≈ 1.
    # Dev. standard di D ≈ 0.13 (n=1000, w=10) -> errore sulla media di 2000 sessioni ≈ 0.003
    rng = np.random.default_rng(12345)
    d = [indice_dispersione(rng.random(1000) < 0.03) for _ in range(2000)]
    assert abs(np.mean(d) - 1.0) < 0.02


def test_qber_fondo_valori_noti():
    assert qber_fondo(_una_raffica(), w=10) == 0.0               # fondo pulito
    assert qber_fondo(_un_errore_per_finestra(), w=10) == 0.1    # fondo = QBER


def test_qber_fondo_non_supera_qber():
    rng = np.random.default_rng(7)
    for _ in range(200):
        e = rng.random(1000) < rng.uniform(0.0, 0.2)
        assert qber_fondo(e) <= qber(e) + 1e-12


