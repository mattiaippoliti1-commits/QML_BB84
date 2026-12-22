"""Passo 18: rivelatore a soglia sul QBER, calibrato e misurato sul validation.

Per ogni replica e tipo di rumore:
  1. soglia dagli H0 del validation (una sola, valida per tutte le f);
  2. FPR controllato sugli H0 del train, che la soglia non ha mai visto;
  3. TPR sugli H1 del validation, per ogni f.
"""
import numpy as np

from src.dataset import carica
from src.evaluate import calibra_soglia, tasso_allarmi
from src.features import NOMI_FEATURE

REPLICHE = range(5)
RUMORI = ("iid_fisso", "ge_fisso", "iid_variabile", "ge_variabile")
VALORI_F = (0.05, 0.10, 0.20)
N_PUB = 1000
COL_QBER = list(NOMI_FEATURE).index("qber")


def qber_per_classe(replica, rumore, f, split):
    """QBER delle sessioni H0 e H1 di uno scenario."""
    X, y = carica(replica, rumore, f, split)
    punteggi = X[:, COL_QBER]
    return punteggi[y == 0], punteggi[y == 1]


for fpr_target in (0.01, 0.05):
    print(f"\n=== FPR richiesto {fpr_target:.0%} ===")
    for rumore in RUMORI:
        soglie, fpr_nuovi = [], []
        tpr = {f: [] for f in VALORI_F}

        for r in REPLICHE:
            # H0 è condiviso tra le f: una f qualsiasi va bene per caricarlo
            h0_val, _ = qber_per_classe(r, rumore, VALORI_F[0], "val")
            h0_train, _ = qber_per_classe(r, rumore, VALORI_F[0], "train")

            soglia = calibra_soglia(h0_val, fpr_target)
            soglie.append(round(soglia * N_PUB))
            fpr_nuovi.append(tasso_allarmi(h0_train, soglia))

            for f in VALORI_F:
                _, h1_val = qber_per_classe(r, rumore, f, "val")
                tpr[f].append(tasso_allarmi(h1_val, soglia))

        print(f"{rumore:14s} soglie (errori) {soglie}  "
              f"FPR su H0 nuovi {np.mean(fpr_nuovi):.4f}")
        for f in VALORI_F:
            print(f"    f = {f:.2f}: TPR {np.mean(tpr[f]):.3f} "
                  f"± {np.std(tpr[f], ddof=1):.3f}")