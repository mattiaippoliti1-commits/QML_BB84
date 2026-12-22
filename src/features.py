"""Estrazione delle feature dalle sessioni BB84.

Regola: ogni funzione riceve SOLO dati pubblici (posizioni, basi, esiti
del confronto dei bit pubblici). Nessuna funzione deve mai ricevere un
oggetto Nascosto: sarebbe una fuga di informazione dal ground truth.
"""
import numpy as np



# Finestra per il QBER di fondo: deve contenere in media ~1 errore di Eve
# anche fuori raffica (w·f/4 ≳ 1 con f = 0.10 -> w ≳ 40), ma restare più
# corta della distanza tipica tra due raffiche (~100 bit pubblici).
# Fissata in esplorazione (Fase 3), da non ritoccare guardando il test.
W_FONDO = 50

def ordina_per_posizione(posizioni, errori, basi):
    """Riordina errori e basi secondo la posizione degli slot.

    Le feature di struttura (finestre, autocorrelazione, raffiche) hanno
    senso solo se i bit sono nell'ordine temporale di trasmissione.
    kind="stable" rende il risultato deterministico anche con posizioni uguali.
    """
    posizioni = np.asarray(posizioni)
    errori = np.asarray(errori, dtype=bool)
    basi = np.asarray(basi)
    if not (posizioni.shape == errori.shape == basi.shape):
        raise ValueError("posizioni, errori e basi devono avere la stessa lunghezza")
    ordine = np.argsort(posizioni, kind="stable")
    return errori[ordine], basi[ordine]


def qber(errori):
    """QBER pubblico: frazione di bit confrontati che risultano in errore (k/n)."""
    errori = np.asarray(errori, dtype=bool)
    if errori.size == 0:
        raise ValueError("sequenza di errori vuota")
    return float(errori.mean())


def qber_per_base(errori, basi):
    """QBER calcolato separatamente sui bit in base Z (0) e in base X (1).

    Restituisce (qber_Z, qber_X). Se una base non ha bit pubblici il suo
    valore è nan (con n = 1000 non succede mai, ma la funzione non deve
    rompersi su sessioni piccole).
    """
    errori = np.asarray(errori, dtype=bool)
    basi = np.asarray(basi)
    risultato = []
    for base in (0, 1):
        maschera = basi == base
        risultato.append(float(errori[maschera].mean()) if maschera.any() else np.nan)
    return tuple(risultato)


# Lunghezza della finestra in bit pubblici, fissata a priori:
# una raffica GE dura ~L_B = 40 slot e tra due bit pubblici passano ~4 slot,
# quindi una raffica copre ~10 bit pubblici.
W_DEFAULT = 10


def conteggi_finestre(errori, w=W_DEFAULT):
    """Numero di errori in ciascuna finestra di w bit consecutivi.

    'errori' deve essere già ordinato per posizione.
    Gli ultimi n % w bit (se ci sono) vengono scartati.
    """
    errori = np.asarray(errori, dtype=bool)
    m = errori.size // w
    if m < 2:
        raise ValueError(f"servono almeno 2 finestre complete (n={errori.size}, w={w})")
    # reshape (m, w): ogni riga è una finestra; sommando sulla riga si contano gli errori
    return errori[: m * w].reshape(m, w).sum(axis=1)


def indice_dispersione(errori, w=W_DEFAULT):
    """Varianza dei conteggi per finestra divisa per quella attesa con errori i.i.d.

    ≈ 1 con errori i.i.d., > 1 con errori a raffiche.
    Con 0 errori (o tutti errori) il rapporto è 0/0: si restituisce 1.0,
    il valore i.i.d. ("nessuna evidenza di struttura"), per non avere nan.
    """
    k = conteggi_finestre(errori, w)
    p = k.sum() / (k.size * w)
    if p == 0.0 or p == 1.0:
        return 1.0
    return float(k.var(ddof=1) / (w * p * (1.0 - p)))


def qber_fondo(errori, w=W_FONDO, quota=0.5):
    """Tasso di errore nella frazione 'quota' di finestre con meno errori.

    Sotto H0 con raffiche misura il rumore dello stato buono;
    sotto H1 include anche gli errori uniformi introdotti da Eve.
    """
    if not 0.0 < quota <= 1.0:
        raise ValueError("quota deve stare in (0, 1]")
    k = np.sort(conteggi_finestre(errori, w))   # finestre dalla più tranquilla
    n_quiete = max(1, int(quota * k.size))
    return float(k[:n_quiete].sum() / (n_quiete * w))



# Ordine delle colonne nella matrice delle feature (uguale per tutti i modelli)
NOMI_FEATURE = ("qber", "delta_zx", "dispersione", "qber_fondo")
# Sottoinsieme usato dai modelli appresi: delta_zx è solo un controllo negativo
FEATURE_MODELLI = ("qber", "dispersione", "qber_fondo")

def estrai_feature(pubblico):
    """Vettore delle feature di UNA sessione, calcolato solo dal Pubblico.

    'pubblico' è qualsiasi oggetto con attributi pos, basi, errori
    (non importiamo la classe da bb84.py: features.py resta indipendente).
    """
    errori, basi = ordina_per_posizione(pubblico.pos, pubblico.errori, pubblico.basi)
    qz, qx = qber_per_base(errori, basi)
    return np.array([
        qber(errori),
        qz - qx,                                 # controllo negativo: atteso inutile
        indice_dispersione(errori, W_DEFAULT),   # forma degli errori, scala raffica
        qber_fondo(errori, W_FONDO),             # rumore fuori raffica
    ])