"""Valutazione dei rivelatori: funziona con qualunque modello che dia un punteggio.

Convenzione: punteggio più alto = più sospetto. Allarme se punteggio > soglia.
"""
import numpy as np


def calibra_soglia(punteggi_h0, fpr_target):
    """Soglia più bassa che produce al massimo fpr_target falsi allarmi su punteggi_h0."""
    punteggi_h0 = np.asarray(punteggi_h0, dtype=float)
    if punteggi_h0.ndim != 1 or punteggi_h0.size == 0:
        raise ValueError("servono punteggi H0 in un array 1D non vuoto")
    if not np.all(np.isfinite(punteggi_h0)):
        raise ValueError("punteggi non finiti (NaN o infinito)")
    if not 0 < fpr_target < 1:
        raise ValueError("fpr_target deve stare tra 0 e 1 (estremi esclusi)")

    # Quanti falsi allarmi ci possiamo permettere. Il + 1e-9 evita che
    # 0.29 * 100 = 28.999999999999996 diventi 28.
    k = int(np.floor(fpr_target * punteggi_h0.size + 1e-9))

    # In ordine decrescente, l'elemento di indice k ha al massimo k valori
    # strettamente maggiori di lui: è la soglia cercata.
    decrescenti = np.sort(punteggi_h0)[::-1]
    return float(decrescenti[k])


def tasso_allarmi(punteggi, soglia):
    """Frazione di sessioni segnalate: è l'FPR se sono H0, il TPR se sono H1."""
    return float(np.mean(np.asarray(punteggi) > soglia))