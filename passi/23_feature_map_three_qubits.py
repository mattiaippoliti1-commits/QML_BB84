"""Passo 23: feature map a 3 qubit, in numpy e in Qiskit."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, partial_trace

COPPIE = ((0, 1), (0, 2), (1, 2))

# BIT[z, i] = valore del qubit i nello stato di base z (z = 0..7).
# Come in Qiskit, il qubit 0 è il bit meno significativo.
BIT = np.array([[(z >> i) & 1 for i in range(3)] for z in range(8)])

# Hadamard su tutti e tre i qubit: matrice 8x8
H1 = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
H3 = np.kron(np.kron(H1, H1), H1)


def fasi(x, s, entanglement=True):
    """Fase accumulata da ciascuno degli 8 stati di base."""
    a = s * np.asarray(x)
    theta = np.zeros(8)
    for i in range(3):
        theta += 2 * a[i] * BIT[:, i]
    if entanglement:
        for i, j in COPPIE:
            diversi = BIT[:, i] ^ BIT[:, j]      # 1 se i due bit sono diversi
            theta += 2 * a[i] * a[j] * diversi
    return theta


def stato(x, s, ripetizioni=2, entanglement=True):
    psi = np.zeros(8, dtype=complex)
    psi[0] = 1                                   # |000>
    for _ in range(ripetizioni):
        psi = H3 @ psi                           # mescola le ampiezze
        psi = np.exp(1j * fasi(x, s, entanglement)) * psi  # scrive i dati
    return psi


def circuito(x, s, ripetizioni=2, entanglement=True):
    a = s * np.asarray(x)
    qc = QuantumCircuit(3)
    for _ in range(ripetizioni):
        for i in range(3):
            qc.h(i)
            qc.p(2 * a[i], i)
        if entanglement:
            for i, j in COPPIE:
                qc.cx(i, j)                      # j diventa i XOR j
                qc.p(2 * a[i] * a[j], j)         # fase solo se i e j diversi
                qc.cx(i, j)                      # ripristina j
    return qc


def kernel(x1, x2, s, **opzioni):
    return abs(np.vdot(stato(x1, s, **opzioni), stato(x2, s, **opzioni))) ** 2


def purezza(x, s, **opzioni):
    """Tr(rho^2) del qubit 0: 1 = separabile dagli altri, 0.5 = massimo entanglement."""
    rho = partial_trace(Statevector(stato(x, s, **opzioni)), [1, 2])
    return rho.purity().real


if __name__ == "__main__":
    x1 = np.array([0.5, -1.0, 1.5])
    x2 = np.array([1.2, 0.3, -0.4])
    s = 0.5

    print(circuito(x1, s, ripetizioni=1).draw(fold=120))

    print("\n1. numpy contro Qiskit: differenza massima tra le ampiezze")
    rng = np.random.default_rng(23)
    for ripetizioni in (1, 2):
        for ent in (False, True):
            diff = 0
            for _ in range(100):
                x = rng.normal(size=3)
                a = stato(x, s, ripetizioni, ent)
                b = Statevector(circuito(x, s, ripetizioni, ent)).data
                diff = max(diff, np.abs(a - b).max())
            print(f"   ripetizioni={ripetizioni} entanglement={ent!s:5}  {diff:.1e}")

    print("\n2. Una ripetizione senza entanglement = prodotto di cos^2")
    k = kernel(x1, x2, s, ripetizioni=1, entanglement=False)
    print(f"   kernel   {k:.6f}")
    print(f"   prodotto {np.prod(np.cos(s * (x1 - x2)) ** 2):.6f}")

    print("\n3. Purezza del qubit 0 (1 = nessun entanglement)")
    for s_prova in (0.1, 0.3, 0.5, 1.0):
        senza = purezza(x1, s_prova, entanglement=False)
        con = purezza(x1, s_prova, entanglement=True)
        print(f"   s={s_prova:.1f}  senza {senza:.4f}   con {con:.4f}")

    print("\n4. Stessa distanza, punti diversi (s = 0.5, d = (1, 0, 0))")
    d = np.array([1.0, 0.0, 0.0])
    for x in (np.zeros(3), np.array([0.0, 1.0, 1.0]), np.array([0.0, 2.0, 2.0])):
        k1 = kernel(x, x + d, 0.5, ripetizioni=1, entanglement=False)
        k2 = kernel(x, x + d, 0.5)
        print(f"   x={x}  prodotto di cos^2 {k1:.4f}   con entanglement {k2:.4f}")