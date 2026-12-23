"""Passo 24: matrice di Gram da statevector, su dati casuali."""
from time import perf_counter

import numpy as np

from src.qml import gram, stati

n, s = 600, 0.3
X = np.random.default_rng(24).normal(size=(n, 3))

print("1. Dimensioni")
print(f"   stati  {stati(X, s).shape}")
print(f"   gram   {gram(X, X, s).shape}")

print("\n2. Lavoro necessario")
print(f"   stati da simulare        {n}")
print(f"   coppie distinte          {n * (n - 1) // 2}")

inizio = perf_counter()
K = gram(X, X, s)
veloce = perf_counter() - inizio

# Stessa matrice, ma risimulando i due stati per ogni coppia (solo 60 sessioni)
m = 60
inizio = perf_counter()
K_lenta = np.array([[gram(X[a:a + 1], X[b:b + 1], s)[0, 0]
                     for b in range(m)] for a in range(m)])
lento = (perf_counter() - inizio) * (n / m) ** 2

print("\n3. Tempi per la matrice 600 x 600")
print(f"   tutta insieme            {veloce * 1000:.0f} ms")
print(f"   coppia per coppia        {lento:.0f} s (stima da {m} sessioni)")
print(f"   differenza massima       {np.abs(K[:m, :m] - K_lenta).max():.1e}")

print("\n4. Angolo della matrice")
print(np.round(K[:4, :4], 3))