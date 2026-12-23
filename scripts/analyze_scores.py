"""Tabelle, intervalli di confidenza e verdetti a partire dai punteggi salvati.

Uso (dalla cartella principale):
    python3 -m scripts.analyze_scores --split val    # collaudo
    python3 -m scripts.analyze_scores --split test   # risultati finali

Scrive results/summary_{split}.csv (tutti i metodi e gli scenari) e
results/comparisons_{split}.csv (i confronti principali del piano).
"""
import argparse
import csv

import numpy as np
from sklearn.metrics import roc_auc_score

from scripts.compute_scores import GRUPPI, METODI, RUMORI, VALORI_F
from src.dataset import etichetta_f
from src.evaluate import bootstrap_appaiato, ic_t, valuta_su_test, verdetto

METRICHE = ("TPR@1%", "FPR@1%", "TPR@5%", "FPR@5%", "AUC")
# Confronti principali, fissati in docs/analysis_plan.md
CONFRONTI = (("quantum", "qber"), ("quantum", "rbf"))
RUMORI_PRINCIPALI = ("ge_fisso", "ge_variabile")
F_PRINCIPALE = 0.05
FPR_PRINCIPALE = 0.01
N_BOOT = 2000
SEED_BOOT = 20261223


def terna(punteggi, rumore, metodo, replica, f):
    """(val_h0, h0, h1) di un metodo in uno scenario."""
    P = punteggi[f"{rumore}__{metodo}"][replica]
    return P[GRUPPI.index("val_h0")], P[GRUPPI.index("h0")], P[GRUPPI.index(f"h1_{etichetta_f(f)}")]


def misura(val_h0, h0, h1):
    """Valori nell'ordine di METRICHE, per una sola replica."""
    y = np.r_[np.zeros(len(h0)), np.ones(len(h1))]
    return [*valuta_su_test(val_h0, h0, h1, 0.01),
            *valuta_su_test(val_h0, h0, h1, 0.05),
            float(roc_auc_score(y, np.r_[h0, h1]))]


def ic_bootstrap(punteggi, rumore, a, b, repliche):
    """IC 95% bootstrap della differenza di TPR a - b, mediata sulle repliche."""
    differenze = np.zeros(N_BOOT)
    for r in range(repliche):
        terne = {m: terna(punteggi, rumore, m, r, F_PRINCIPALE) for m in (a, b)}
        ris = bootstrap_appaiato(terne, FPR_PRINCIPALE, N_BOOT, seed=[SEED_BOOT, r])
        differenze += (ris[a][:, 0] - ris[b][:, 0]) / repliche
    return np.percentile(differenze, [2.5, 97.5])


def scrivi_csv(percorso, intestazione, righe):
    with open(percorso, "w", newline="") as file:
        scrittore = csv.writer(file)
        scrittore.writerow(intestazione)
        scrittore.writerows(righe)
    print(f"Salvato {percorso}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), default="val")
    split = parser.parse_args().split

    with np.load(f"results/scores_{split}.npz") as dati:
        punteggi = {nome: dati[nome] for nome in dati.files}
    repliche = len(punteggi[f"{RUMORI[0]}__{METODI[0]}"])

    # valori[rumore, f, metodo] ha forma (repliche, metriche)
    valori = {(rumore, f, m): np.array([misura(*terna(punteggi, rumore, m, r, f))
                                        for r in range(repliche)])
              for rumore in RUMORI for f in VALORI_F for m in METODI}

    # 1) Tabella completa (descrittiva)
    righe = []
    for (rumore, f, m), v in valori.items():
        for j, metrica in enumerate(METRICHE):
            media, basso, alto = ic_t(v[:, j])
            righe.append((rumore, f, m, metrica, *(round(x, 5) for x in
                          (media, v[:, j].std(ddof=1), basso, alto))))
    for j, metrica in enumerate(METRICHE):
        print(f"\n{metrica:14s} f     " + "".join(f"{m:>17s}" for m in METODI))
        for rumore in RUMORI:
            for f in VALORI_F:
                celle = "".join(f"    {v[:, j].mean():.3f} ± {v[:, j].std(ddof=1):.3f}"
                                for v in (valori[rumore, f, m] for m in METODI))
                print(f"{rumore:14s} {f:.2f}  {celle}")

    # 2) Confronti principali
    print(f"\nCONFRONTI PRINCIPALI ({split}, f = {F_PRINCIPALE}, TPR a FPR 1%, {repliche} repliche)")
    confronti = []
    for a, b in CONFRONTI:
        for rumore in RUMORI_PRINCIPALI:
            d = valori[rumore, F_PRINCIPALE, a][:, 0] - valori[rumore, F_PRINCIPALE, b][:, 0]
            media, basso, alto = ic_t(d)
            b_basso, b_alto = ic_bootstrap(punteggi, rumore, a, b, repliche)
            esito = verdetto(basso, alto)
            confronti.append((rumore, a, b, *(round(float(x), 5) for x in
                              (media, d.std(ddof=1), basso, alto, b_basso, b_alto)), esito))
            print(f"{a} - {b:5s} {rumore:13s} {media:+.3f}  IC t [{basso:+.3f}; {alto:+.3f}]"
                  f"  bootstrap [{b_basso:+.3f}; {b_alto:+.3f}]  -> {esito}")

    print()
    scrivi_csv(f"results/summary_{split}.csv",
               ("rumore", "f", "metodo", "metrica", "media", "dev_std", "ic_basso", "ic_alto"), righe)
    scrivi_csv(f"results/comparisons_{split}.csv",
               ("rumore", "a", "b", "media", "dev_std", "t_basso", "t_alto",
                "boot_basso", "boot_alto", "verdetto"), confronti)


if __name__ == "__main__":
    main()