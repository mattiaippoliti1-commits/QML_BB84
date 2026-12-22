"""Passo 16 — Esplorazione delle feature sul TRAIN (replica 0).

Chiude la Fase 3. Usa SOLO il train: validation e test restano intatti.
Produce:
  1. AUC di ogni feature nei 12 scenari -> stampa + results/train_feature_auc.csv
  2. istogrammi H0/H1, una figura per ogni f -> results/figures/train_histograms_fXXXX.png
  3. correlazione tra feature sotto H0 -> results/figures/train_correlation_h0.png
  4. scatter QBER vs QBER di fondo (f = 0.05) -> results/figures/train_scatter_qber_fondo.png
"""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from src.dataset import carica, etichetta_f
from src.features import NOMI_FEATURE

REPLICA = 0
SPLIT = "train"        # mai val o test in esplorazione
F_SCATTER = 0.05       # lo scenario non saturato, il più informativo
CARTELLA_RISULTATI = Path("results")
CARTELLA_FIG = CARTELLA_RISULTATI / "figures"


def bordi_istogramma(valori, max_bin=40):
    """Bordi allineati alla griglia dei valori possibili.

    Per feature discrete (QBER = k/n) i bordi cadono a metà tra due valori
    consecutivi, con larghezza multipla del passo: niente effetto 'a pettine'.
    Per feature quasi continue il passo minimo è minuscolo e si ottiene
    un istogramma normale con circa max_bin bin.
    """
    u = np.unique(valori)
    if u.size < 2:
        return np.array([u[0] - 0.5, u[0] + 0.5])
    passo = np.min(np.diff(u))
    k = max(1, int(np.ceil((u[-1] - u[0]) / passo / max_bin)))
    larghezza = k * passo
    return np.arange(u[0] - passo / 2, u[-1] + larghezza, larghezza)


def auc_e_istogrammi(rumori, valori_f):
    """Calcola le AUC e salva una figura di istogrammi per ogni f."""
    righe = []
    for f in valori_f:
        fig, assi = plt.subplots(len(rumori), len(NOMI_FEATURE), squeeze=False,
                                 figsize=(4 * len(NOMI_FEATURE), 2.6 * len(rumori)))
        for i, rumore in enumerate(rumori):
            X, y = carica(REPLICA, rumore, f, SPLIT)
            for j, nome in enumerate(NOMI_FEATURE):
                auc = roc_auc_score(y, X[:, j])
                righe.append({"rumore": rumore, "f": f, "feature": nome, "auc": round(auc, 3)})

                ax = assi[i, j]
                bordi = bordi_istogramma(X[:, j])
                ax.hist(X[y == 0, j], bins=bordi, alpha=0.5, label="H0")
                ax.hist(X[y == 1, j], bins=bordi, alpha=0.5, label="H1")
                ax.set_title(f"{rumore} — {nome} (AUC {auc:.2f})", fontsize=9)
        assi[0, 0].legend()
        fig.suptitle(f"Train, replica {REPLICA}, f = {f}")
        fig.tight_layout()
        fig.savefig(CARTELLA_FIG / f"train_histograms_{etichetta_f(f)}.png", dpi=120)
        plt.close(fig)
    return righe


def stampa_e_salva_auc(righe, rumori, valori_f):
    """Tabella a schermo (una riga per scenario) e CSV in formato lungo."""
    auc = {(r["rumore"], r["f"], r["feature"]): r["auc"] for r in righe}
    print(f"{'rumore':<14} {'f':>5}  " + "  ".join(f"{n:>11}" for n in NOMI_FEATURE))
    for rumore in rumori:
        for f in valori_f:
            valori = "  ".join(f"{auc[(rumore, f, n)]:>11.2f}" for n in NOMI_FEATURE)
            print(f"{rumore:<14} {f:>5.2f}  {valori}")

    percorso = CARTELLA_RISULTATI / "train_feature_auc.csv"
    with open(percorso, "w", newline="") as file:
        scrittore = csv.DictWriter(file, fieldnames=["rumore", "f", "feature", "auc"])
        scrittore.writeheader()
        scrittore.writerows(righe)
    print(f"\nAUC salvate in {percorso}")


def correlazione_h0(rumori, f_qualsiasi):
    """Correlazione tra feature dentro la sola classe H0 (ridondanza, non effetto di Eve)."""
    fig, assi = plt.subplots(1, len(rumori), figsize=(4.2 * len(rumori), 4.2),
                             layout="constrained")
    for ax, rumore in zip(assi, rumori):
        X, y = carica(REPLICA, rumore, f_qualsiasi, SPLIT)   # H0 è uguale per ogni f
        C = np.corrcoef(X[y == 0], rowvar=False)
        im = ax.imshow(C, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(len(NOMI_FEATURE)), NOMI_FEATURE, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(NOMI_FEATURE)), NOMI_FEATURE, fontsize=8)
        for a in range(len(NOMI_FEATURE)):
            for b in range(len(NOMI_FEATURE)):
                ax.text(b, a, f"{C[a, b]:.2f}", ha="center", va="center", fontsize=8)
        ax.set_title(rumore, fontsize=10)
    fig.colorbar(im, ax=assi, shrink=0.8, label="correlazione (solo H0)")
    fig.savefig(CARTELLA_FIG / "train_correlation_h0.png", dpi=120)
    plt.close(fig)


def scatter_qber_fondo(rumori):
    """QBER contro QBER di fondo: sotto H0 GE ci si aspetta una retta per l'origine."""
    i_q, i_fo = NOMI_FEATURE.index("qber"), NOMI_FEATURE.index("qber_fondo")
    fig, assi = plt.subplots(1, len(rumori), figsize=(4.2 * len(rumori), 4), sharey=True)
    for ax, rumore in zip(assi, rumori):
        X, y = carica(REPLICA, rumore, F_SCATTER, SPLIT)
        for classe, etichetta in ((0, "H0"), (1, "H1")):
            ax.scatter(X[y == classe, i_q], X[y == classe, i_fo], s=5, alpha=0.4, label=etichetta)
        ax.set_title(rumore, fontsize=10)
        ax.set_xlabel("QBER")
    assi[0].set_ylabel("QBER di fondo")
    assi[0].legend()
    fig.suptitle(f"Train, replica {REPLICA}, f = {F_SCATTER}")
    fig.tight_layout()
    fig.savefig(CARTELLA_FIG / "train_scatter_qber_fondo.png", dpi=120)
    plt.close(fig)


def main():
    meta = json.loads(Path("data/metadata.json").read_text())
    rumori, valori_f = meta["rumori"], meta["f"]
    CARTELLA_FIG.mkdir(parents=True, exist_ok=True)

    righe = auc_e_istogrammi(rumori, valori_f)
    stampa_e_salva_auc(righe, rumori, valori_f)
    correlazione_h0(rumori, valori_f[0])
    scatter_qber_fondo(rumori)
    print(f"Figure salvate in {CARTELLA_FIG}/")


if __name__ == "__main__":
    main()