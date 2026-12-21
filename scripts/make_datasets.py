"""Genera e salva i dataset di feature per tutte le repliche.

Uso (dalla cartella principale):
    python3 -m scripts.make_datasets               # 5 repliche (~8-10 min)
    python3 -m scripts.make_datasets --repliche 1  # prova veloce

Per ogni replica r e configurazione di rumore salva data/rep{r}/{rumore}.npz
con H0 (condiviso tra le f) e H1 per ogni f del nucleo, in train/val/test.
In data/metadata.json registra tutto ciò che serve per rigenerare i dati.
"""
import argparse
import json
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from src.dataset import (DIMENSIONI, SEED_BASE, SPLIT, chiave_seed,
                         etichetta_f, genera_gruppo)
from src.features import NOMI_FEATURE, W_DEFAULT, W_FONDO
from src.scenari import carica_config, costruisci_canale, griglia

F_NUCLEO = (0.05, 0.10, 0.20)   # nucleo di 12 scenari proposto a fine Fase 2
N_PUB = 1000


def info_git():
    """Hash del commit corrente e se ci sono modifiche non committate."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        stato = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                               text=True, check=True).stdout.strip()
        return commit, bool(stato)
    except (OSError, subprocess.CalledProcessError):
        return "sconosciuto", True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repliche", type=int, default=5)
    parser.add_argument("--cartella", default="data")
    args = parser.parse_args()

    cfg = carica_config("configs/scenarios.yaml")
    scenari = [s for s in griglia(cfg)
               if s.n == N_PUB and any(np.isclose(s.f, f) for f in F_NUCLEO)]
    rumori = sorted({s.rumore for s in scenari})
    valori_N = {s.N for s in scenari}
    assert len(valori_N) == 1, f"mi aspettavo un solo N per n = {N_PUB}, trovati {valori_N}"
    N = valori_N.pop()

    commit, sporco = info_git()
    if sporco:
        print("ATTENZIONE: modifiche non committate. Il commit registrato "
              "non descrive esattamente il codice usato: committa e rilancia.")

    t_inizio = time.perf_counter()
    for r in range(args.repliche):
        cartella_rep = Path(args.cartella) / f"rep{r}"
        cartella_rep.mkdir(parents=True, exist_ok=True)
        for rumore in rumori:
            t0 = time.perf_counter()
            canale = costruisci_canale(rumore, cfg=cfg)
            matrici = {}
            for split, n_sessioni in DIMENSIONI.items():
                # H0: una sola volta, la chiave non contiene f
                matrici[f"h0_{split}"] = genera_gruppo(
                    n_sessioni, N, N_PUB, 0.0, canale, chiave_seed(r, rumore, split, 0))
                # H1: un gruppo per ogni f
                for f in F_NUCLEO:
                    matrici[f"h1_{etichetta_f(f)}_{split}"] = genera_gruppo(
                        n_sessioni, N, N_PUB, f, canale, chiave_seed(r, rumore, split, 1, f))
            np.savez_compressed(cartella_rep / f"{rumore}.npz", **matrici)
            print(f"rep{r}  {rumore:<14} salvato  ({time.perf_counter() - t0:.0f} s)")

    metadati = {
        "creato": datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit,
        "modifiche_non_committate": sporco,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "seed_base": SEED_BASE,
        "id_split": SPLIT,
        "sessioni_per_classe": DIMENSIONI,
        "repliche": args.repliche,
        "rumori": rumori,
        "f": list(F_NUCLEO),
        "N": N,
        "n_pub": N_PUB,
        "feature": list(NOMI_FEATURE),
        "w_dispersione": W_DEFAULT,
        "w_fondo": W_FONDO,
    }
    percorso_meta = Path(args.cartella) / "metadata.json"
    percorso_meta.write_text(json.dumps(metadati, indent=2, ensure_ascii=False))
    print(f"\nFatto in {time.perf_counter() - t_inizio:.0f} s. Metadati: {percorso_meta}")


if __name__ == "__main__":
    main()