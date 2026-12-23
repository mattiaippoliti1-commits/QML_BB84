"""Passo 22: quantum kernel con un solo qubit, con Qiskit."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

# Spiegazione: il kernel quantistico è definito come la fedeltà tra due stati quantistici preparati da 
# due vettori di input x1 e x2. In questo esempio, il kernel è calcolato usando un solo qubit, 
# con una porta Hadamard seguita da una rotazione di fase dipendente dall'input.

def stato(x, s):
    """Stato dopo H e P(2*s*x): (|0> + e^{i 2 s x}|1>) / sqrt(2)."""
    return np.array([1, np.exp(2j * s * x)]) / np.sqrt(2)


def kernel(x1, x2, s):
    """Fidelity kernel: |<psi(x1)|psi(x2)>|^2."""
    # vdot coniuga il primo argomento, come il bra
    return abs(np.vdot(stato(x1, s), stato(x2, s))) ** 2


def circuito(x, s):
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.p(2 * s * x, 0)
    return qc


# 1. Tre modi di calcolare lo stesso numero
x1, x2, s = 0.3, 1.5, 0.5
a_mano = kernel(x1, x2, s)
formula = np.cos(s * (x1 - x2)) ** 2
# Preparo x2, poi applico il circuito di x1 al contrario:
# la probabilità di misurare 0 è il kernel.
prova = circuito(x2, s).compose(circuito(x1, s).inverse())
p0 = Statevector(prova).probabilities()[0]
print("1. Stesso kernel in tre modi")
print(f"   prodotto scalare  {a_mano:.6f}")
print(f"   formula cos^2     {formula:.6f}")
print(f"   P(0) in Qiskit    {p0:.6f}")

# 2. Su hardware P(0) si può solo stimare contando gli esiti
rng = np.random.default_rng(22)
print("\n2. Stima di P(0) con un numero finito di misure")
for misure in (100, 1000, 10000):
    stima = rng.binomial(misure, p0) / misure
    print(f"   {misure:>6} misure  {stima:.4f}")

# 3. Confronto con l'RBF, ponendo gamma = s^2
print("\n3. cos^2(s d) contro exp(-s^2 d^2)")
print("     s   gamma     d   quantum     RBF")
for s in (0.1, 0.3, 1.0):
    for d in (0.5, 1.0, 2.0, 3.0):
        q = kernel(d, 0.0, s)
        r = np.exp(-(s**2) * d**2)
        print(f"   {s:.1f}    {s**2:.2f}   {d:.1f}    {q:.4f}   {r:.4f}")