"""Quantum kernel: feature map a 3 qubit simulata con statevector esatto."""
import numpy as np

N_QUBIT = 3
COPPIE = ((0, 1), (0, 2), (1, 2))

# BIT[z, i] = valore del qubit i nello stato di base z.
# Come in Qiskit, il qubit 0 è il bit meno significativo.
BIT = np.array([[(z >> i) & 1 for i in range(N_QUBIT)] for z in range(2**N_QUBIT)])

_H1 = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
H3 = np.kron(np.kron(_H1, _H1), _H1)


def fasi(X, s, entanglement=True):
    """Fasi (n, 8): una riga per sessione, una colonna per stato di base."""
    A = s * np.asarray(X, dtype=float)
    if A.ndim != 2 or A.shape[1] != N_QUBIT:
        raise ValueError(f"X deve avere forma (n, {N_QUBIT}), non {A.shape}")
    theta = 2 * A @ BIT.T
    if entanglement:
        for i, j in COPPIE:
            diversi = BIT[:, i] ^ BIT[:, j]
            theta += 2 * np.outer(A[:, i] * A[:, j], diversi)
    return theta


def stati(X, s, ripetizioni=2, entanglement=True):
    """Statevector (n, 8) di tutte le sessioni, una per riga."""
    fattori = np.exp(1j * fasi(X, s, entanglement))
    psi = np.zeros(fattori.shape, dtype=complex)
    psi[:, 0] = 1
    for _ in range(ripetizioni):
        # Gli stati sono righe: psi @ H3 equivale a H3 @ psi (H3 è simmetrica)
        psi = fattori * (psi @ H3)
    return psi


def gram(X1, X2, s, ripetizioni=2, entanglement=True):
    """Matrice K (n1, n2) con K[a, b] = |<psi(X1[a])|psi(X2[b])>|^2."""
    psi1 = stati(X1, s, ripetizioni, entanglement)
    psi2 = stati(X2, s, ripetizioni, entanglement)
    return np.abs(psi1.conj() @ psi2.T) ** 2