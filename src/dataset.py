"""Generazione dei dataset di feature per gli esperimenti.

Ogni gruppo di sessioni (replica, rumore, split, classe, f) ha un seed
ricavato deterministicamente dalle sue coordinate: il dataset è
"congelato" perché si rigenera identico dalla sola chiave.
"""
import zlib

import numpy as np
from pathlib import Path
from src.bb84 import genera_sessioni_canale
from src.features import estrai_feature

# Seed principale del progetto: cambiarlo rigenera TUTTI i dataset
SEED_BASE = 20261221

# Identificativi interi degli split (fissi: cambiarli cambia i seed)
SPLIT = {"train": 0, "val": 1, "test": 2}

# Sessioni per classe e per split (vedi discussione: FPR 1% stimato su 2000 H0)
DIMENSIONI = {"train": 1000, "val": 2000, "test": 2000}


def chiave_seed(replica, rumore, split, classe, f=None):
    """Lista di interi che individua un gruppo di sessioni.

    classe = 0 (H0, nessun attacco): f deve essere None -> H0 condiviso tra le f.
    classe = 1 (H1, attacco): f obbligatorio e > 0.
    """
    if split not in SPLIT:
        raise ValueError(f"split sconosciuto: {split!r} (ammessi: {list(SPLIT)})")
    if classe not in (0, 1):
        raise ValueError("classe deve essere 0 (H0) o 1 (H1)")
    if replica < 0:
        raise ValueError("replica deve essere >= 0")

    # crc32 e non hash(): hash() delle stringhe cambia a ogni avvio di Python
    id_rumore = zlib.crc32(rumore.encode("utf-8"))
    chiave = [SEED_BASE, replica, id_rumore, SPLIT[split], classe]

    if classe == 0:
        if f is not None:
            raise ValueError("H0 non dipende da f: non passare f per classe 0")
    else:
        if f is None or f <= 0:
            raise ValueError("H1 richiede f > 0")
        chiave.append(round(f * 10_000))   # f = 0.05 -> 500 (intero, niente float nel seed)
    return chiave


def genera_gruppo(n_sessioni, N, n_pub, f, canale, chiave):
    """Genera n_sessioni sessioni e restituisce la matrice delle feature.

    Forma: (n_sessioni, len(NOMI_FEATURE)). Si usano solo i dati pubblici:
    il Nascosto restituito dal simulatore viene scartato qui.
    """
    sessioni = genera_sessioni_canale(n_sessioni, N, f, canale, n_pub, chiave)
    return np.array([estrai_feature(pub) for pub, _ in sessioni])



def etichetta_f(f):
    """Etichetta testuale di f per i nomi dei file: 0.05 -> 'f0500'."""
    return f"f{round(f * 10_000):04d}"


def carica(replica, rumore, f, split, cartella="data", consenti_test=False):
    """Carica (X, y) di uno scenario: H0 e H1 impilati, y = 0 per H0 e 1 per H1.

    Il test set è bloccato: va richiesto esplicitamente con consenti_test=True,
    da usare solo nella Fase 6. Così la regola "il test non si guarda prima"
    è un vincolo del codice e non solo una promessa.
    """
    if split not in SPLIT:
        raise ValueError(f"split sconosciuto: {split!r}")
    if split == "test" and not consenti_test:
        raise PermissionError("test set bloccato fino alla Fase 6: passa consenti_test=True")

    percorso = Path(cartella) / f"rep{replica}" / f"{rumore}.npz"
    with np.load(percorso) as dati:
        X0 = dati[f"h0_{split}"]
        X1 = dati[f"h1_{etichetta_f(f)}_{split}"]
    X = np.vstack([X0, X1])
    y = np.r_[np.zeros(len(X0), dtype=int), np.ones(len(X1), dtype=int)]
    return X, y


def carica_train_misto(replica, rumore, valori_f, n_per_classe, cartella="data"):
    """Train con H1 diviso in parti uguali tra le f: il modello non sa quale f avrà Eve.

    Prende le prime sessioni di ogni gruppo: sono indipendenti tra loro,
    quindi non serve sorteggiarle e il risultato è sempre lo stesso.
    """
    if n_per_classe % len(valori_f) != 0:
        raise ValueError("n_per_classe deve essere divisibile per il numero di f")
    n_per_f = n_per_classe // len(valori_f)

    blocchi_h1 = []
    for f in valori_f:
        X, y = carica(replica, rumore, f, "train", cartella)
        X0, X1 = X[y == 0], X[y == 1]      # X0 è lo stesso per ogni f
        if len(X0) < n_per_classe or len(X1) < n_per_f:
            raise ValueError("sessioni di train insufficienti")
        blocchi_h1.append(X1[:n_per_f])

    X = np.vstack([X0[:n_per_classe], *blocchi_h1])
    y = np.r_[np.zeros(n_per_classe, dtype=int), np.ones(n_per_classe, dtype=int)]
    return X, y