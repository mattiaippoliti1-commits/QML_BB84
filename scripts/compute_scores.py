"""Addestra i cinque metodi e salva i punteggi di ogni sessione valutata.

Uso (dalla cartella principale):
    python3 -m scripts.compute_scores --split val    # collaudo
    python3 -m scripts.compute_scores --split test   # UNA volta sola (vedi docs/analysis_plan.md)

results/scores_{split}.npz contiene un array per ogni coppia rumore-metodo,
di forma (repliche, gruppi, sessioni), con i gruppi nell'ordine di GRUPPI.
Tabelle, bootstrap e figure partono da qui: il test non va mai riaperto.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from scripts.make_datasets import info_git
from src.baselines import addestra_baseline
from src.dataset import carica, carica_train_misto, etichetta_f
from src.qml import cerca_svm_quantum

RUMORI = ("iid_fisso", "ge_fisso", "iid_variabile", "ge_variabile")
VALORI_F = (0.05, 0.10, 0.20)
METODI = ("qber", "logistica", "rbf", "quantum", "senza_ent")
N_TRAIN = 300   # per classe
# Sessioni con feature identiche devono avere punteggi identici: senza
# arrotondare, errori di circa 1e-12 romperebbero i pareggi a caso
DECIMALI = 9
# val_h0 calibra la soglia; h0 e h1_* sono le sessioni valutate
GRUPPI = ("val_h0", "h0") + tuple(f"h1_{etichetta_f(f)}" for f in VALORI_F)


def addestra_modelli(X, y):
    """{metodo: funzione punteggio}, tutti addestrati sulle stesse sessioni."""
    modelli = addestra_baseline(X, y)
    modelli["quantum"] = cerca_svm_quantum(X, y).decision_function
    modelli["senza_ent"] = cerca_svm_quantum(X, y, entanglement=False).decision_function
    return modelli


def carica_gruppi(replica, rumore, split):
    """Matrici delle feature da valutare, nell'ordine di GRUPPI."""
    X, y = carica(replica, rumore, VALORI_F[0], "val")
    gruppi = [X[y == 0]]
    for i, f in enumerate(VALORI_F):
        X, y = carica(replica, rumore, f, split, consenti_test=(split == "test"))
        if i == 0:
            gruppi.append(X[y == 0])   # H0 è lo stesso per ogni f
        gruppi.append(X[y == 1])
    return gruppi


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--repliche", type=int, default=10)
    args = parser.parse_args()

    uscita = Path(f"results/scores_{args.split}.npz")
    commit, sporco = info_git()
    if args.split == "test":
        if uscita.exists():
            raise SystemExit(f"{uscita} esiste già: il test si apre una volta sola.")
        if sporco:
            raise SystemExit("Modifiche non committate: committa prima di aprire il test.")

    punteggi = {}
    for rumore in RUMORI:
        per_metodo = {m: [] for m in METODI}
        for r in range(args.repliche):
            modelli = addestra_modelli(*carica_train_misto(r, rumore, VALORI_F, N_TRAIN))
            gruppi = carica_gruppi(r, rumore, args.split)
            for m in METODI:
                per_metodo[m].append([np.round(modelli[m](X), DECIMALI) for X in gruppi])
            print(f"{rumore:14s} rep{r} fatto", flush=True)
        for m in METODI:
            punteggi[f"{rumore}__{m}"] = np.array(per_metodo[m])

    uscita.parent.mkdir(exist_ok=True)
    np.savez_compressed(uscita, **punteggi)
    metadati = {"creato": datetime.now().isoformat(timespec="seconds"),
                "git_commit": commit, "modifiche_non_committate": sporco,
                "split": args.split, "repliche": args.repliche, "gruppi": GRUPPI}
    uscita.with_suffix(".json").write_text(json.dumps(metadati, indent=2))
    print(f"\nSalvato {uscita}")


if __name__ == "__main__":
    main()