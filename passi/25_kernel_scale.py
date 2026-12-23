"""Passo 25: controlli di sanità del quantum kernel e scala degli angoli s.

Usa SOLO il train misto della replica 0. Qui s non viene scelta: si guarda
soltanto che la griglia copra kernel da quasi piatti a molto stretti.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel

from src.baselines import GRIGLIA_RBF, preprocessore
from src.dataset import carica_train_misto
from src.qml import gram

REPLICA = 0
RUMORI = ("iid_fisso", "ge_fisso", "iid_variabile", "ge_variabile")
VALORI_F = (0.05, 0.10, 0.20)
N_TRAIN = 300   # per classe
RUMORE_FIGURA = "ge_variabile"
FIGURA = Path("results/figures/kernel_matrices.png")

# Per s*d piccolo il kernel somiglia a un RBF con gamma = s^2 (passo 22)
SCALE = np.sqrt(GRIGLIA_RBF["svc__gamma"])


def fuori_diagonale(K):
    """Valori delle coppie distinte (la diagonale vale sempre 1)."""
    return K[np.triu_indices(len(K), k=1)]


def dimensione_efficace(K):
    """Quanti autovalori servono per il 99% della traccia di K."""
    autovalori = np.linalg.eigvalsh(K)[::-1]
    quota = np.cumsum(autovalori) / autovalori.sum()
    return int(np.searchsorted(quota, 0.99) + 1)


def tabella(rumore, Z):
    print(f"\n{rumore}   (|z| massimo = {np.abs(Z).max():.1f})")
    print("     s    gamma   media  dev.std   dim   falsi vicini   media RBF")
    for s in SCALE:
        K = gram(Z, Z, s)
        assert np.allclose(np.diag(K), 1)
        q = fuori_diagonale(K)
        r = fuori_diagonale(rbf_kernel(Z, gamma=s**2))
        # Coppie lontane per l'RBF che il coseno, periodico, fa sembrare vicine
        falsi = np.mean((r < 0.01) & (q > 0.5))
        print(f"   {s:.3f}   {s**2:.2f}   {q.mean():.3f}   {q.std():.3f}   "
              f"{dimensione_efficace(K):3d}     {falsi:7.2%}       {r.mean():.3f}")


def disegna(Z):
    # Dentro ogni blocco (H0, poi H1 per f crescente) ordina per QBER
    n_f = N_TRAIN // len(VALORI_F)
    bordi = [0, N_TRAIN, N_TRAIN + n_f, N_TRAIN + 2 * n_f, 2 * N_TRAIN]
    ordine = np.concatenate([a + np.argsort(Z[a:b, 0]) for a, b in zip(bordi, bordi[1:])])
    Z = Z[ordine]
    centri = [(a + b) / 2 for a, b in zip(bordi, bordi[1:])]
    nomi = ["H0"] + [f"f={f:.2f}" for f in VALORI_F]

    fig, assi = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
    for ax, s in zip(assi, SCALE[[0, 2, 4]]):
        immagine = ax.imshow(gram(Z, Z, s), vmin=0, vmax=1, cmap="Blues")
        for b in bordi[1:-1]:
            ax.axhline(b - 0.5, color="0.35", lw=0.8)
            ax.axvline(b - 0.5, color="0.35", lw=0.8)
        ax.set_xticks(centri, nomi, fontsize=8)
        ax.set_yticks(centri, nomi, fontsize=8)
        ax.tick_params(length=0)
        ax.set_title(f"s = {s:.2f}")
    fig.colorbar(immagine, ax=assi, label="kernel tra due sessioni", shrink=0.85)
    fig.suptitle(f"Matrice di Gram sul train ({RUMORE_FIGURA})")
    FIGURA.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURA, dpi=150)
    plt.close(fig)


for rumore in RUMORI:
    X, _ = carica_train_misto(REPLICA, rumore, VALORI_F, N_TRAIN)
    Z = preprocessore().fit_transform(X)   # 3 feature standardizzate
    tabella(rumore, Z)
    if rumore == RUMORE_FIGURA:
        disegna(Z)

print(f"\nSalvata {FIGURA}")