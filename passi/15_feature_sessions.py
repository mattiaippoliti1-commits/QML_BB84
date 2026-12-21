"""Passo 15 — Feature calcolate su sessioni vere H0/H1.

Per ognuna delle 4 configurazioni di rumore (n = 1000, f = 0.10):
- genera 500 sessioni H0 (f = 0) e 500 sessioni H1, con seed diversi;
- calcola le feature SOLO dal Pubblico;
- stampa la media per classe e l'AUC di ogni feature presa da sola;
- salva gli istogrammi in results/figures/feature_histograms.png.

AUC < 0.5 significa che la feature DIMINUISCE sotto H1 (es. la dispersione):
separa comunque, basta invertirne il segno.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from src.bb84 import genera_sessioni_canale
from src.features import NOMI_FEATURE, estrai_feature
from src.scenari import carica_config, costruisci_canale, griglia

N_SESSIONI = 500
# F = 0.10
F = 0.05
N_PUB = 1000
SEED_H0, SEED_H1 = 1500, 2500   # diversi: H0 e H1 non devono condividere fluttuazioni


def matrice_feature(sessioni):
    # Solo il primo elemento della coppia: il Nascosto non entra mai nelle feature
    return np.array([estrai_feature(pub) for pub, _ in sessioni])


# def main():
    # scenari = [s for s in griglia(carica_config("configs/scenarios.yaml"))
    #            if s.n == N_PUB and np.isclose(s.f, F)]
    # fig, assi = plt.subplots(len(scenari), len(NOMI_FEATURE), squeeze=False,
    #                          figsize=(4 * len(NOMI_FEATURE), 2.6 * len(scenari)))

    # for i, s in enumerate(scenari):
    #     canale = costruisci_canale(s)
    #     X0 = matrice_feature(genera_sessioni_canale(N_SESSIONI, s.N, 0.0, canale, s.n, SEED_H0))
    #     X1 = matrice_feature(genera_sessioni_canale(N_SESSIONI, s.N, s.f, canale, s.n, SEED_H1))
    #     y = np.r_[np.zeros(len(X0)), np.ones(len(X1))]

    #     print(f"\n=== rumore: {s.rumore} (f = {s.f}, n = {s.n}) ===")
    #     print(f"{'feature':<12} {'media H0':>10} {'media H1':>10} {'AUC':>6}")
    #     for j, nome in enumerate(NOMI_FEATURE):
    #         valori = np.r_[X0[:, j], X1[:, j]]
    #         auc = roc_auc_score(y, valori)
    #         print(f"{nome:<12} {X0[:, j].mean():>10.4f} {X1[:, j].mean():>10.4f} {auc:>6.2f}")

    #         ax = assi[i, j]
    #         bordi = np.histogram_bin_edges(valori, bins=30)   # stessi bordi per H0 e H1
    #         ax.hist(X0[:, j], bins=bordi, alpha=0.5, label="H0")
    #         ax.hist(X1[:, j], bins=bordi, alpha=0.5, label="H1")
    #         ax.set_title(f"{s.rumore} — {nome} (AUC {auc:.2f})", fontsize=9)

    # assi[0, 0].legend()
    # fig.tight_layout()
    # cartella = Path("results/figures")
    # cartella.mkdir(parents=True, exist_ok=True)
    # fig.savefig(cartella / "feature_histograms.png", dpi=120)
    # print(f"\nFigura salvata in {cartella / 'feature_histograms.png'}")


def main():
    cfg = carica_config("configs/scenarios.yaml")   # NUOVO: config letta una volta sola
    scenari = [s for s in griglia(cfg)               # CAMBIATO: usa la variabile cfg
               if s.n == N_PUB and np.isclose(s.f, F)]
    fig, assi = plt.subplots(len(scenari), len(NOMI_FEATURE), squeeze=False,
                             figsize=(4 * len(NOMI_FEATURE), 2.6 * len(scenari)))

    for i, s in enumerate(scenari):
        # canale = costruisci_canale(s, cfg=cfg)       # CAMBIATO: passa anche cfg

        canale = costruisci_canale(s.rumore, cfg=cfg)   # il nome del rumore, non lo Scenario

        X0 = matrice_feature(genera_sessioni_canale(N_SESSIONI, s.N, 0.0, canale, s.n, SEED_H0))
        X1 = matrice_feature(genera_sessioni_canale(N_SESSIONI, s.N, s.f, canale, s.n, SEED_H1))
        y = np.r_[np.zeros(len(X0)), np.ones(len(X1))]

        print(f"\n=== rumore: {s.rumore} (f = {s.f}, n = {s.n}) ===")
        print(f"{'feature':<12} {'media H0':>10} {'media H1':>10} {'AUC':>6}")
        for j, nome in enumerate(NOMI_FEATURE):
            valori = np.r_[X0[:, j], X1[:, j]]
            auc = roc_auc_score(y, valori)
            print(f"{nome:<12} {X0[:, j].mean():>10.4f} {X1[:, j].mean():>10.4f} {auc:>6.2f}")

            ax = assi[i, j]
            bordi = np.histogram_bin_edges(valori, bins=30)   # stessi bordi per H0 e H1
            ax.hist(X0[:, j], bins=bordi, alpha=0.5, label="H0")
            ax.hist(X1[:, j], bins=bordi, alpha=0.5, label="H1")
            ax.set_title(f"{s.rumore} — {nome} (AUC {auc:.2f})", fontsize=9)

    assi[0, 0].legend()
    fig.tight_layout()
    cartella = Path("results/figures")
    cartella.mkdir(parents=True, exist_ok=True)
    fig.savefig(cartella / "feature_histograms.png", dpi=120)
    print(f"\nFigura salvata in {cartella / 'feature_histograms.png'}")

if __name__ == "__main__":
    main()