"""Rigenera dati, risultati e figure con un solo comando.

Uso (dalla cartella principale):
    python3 -m scripts.run_all

I passi lunghi si saltano se il loro file esiste già: per ripartire da zero
bisogna togliere data/ e i file .npz in results/. Se un passo fallisce ci si ferma.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

# (modulo e argomenti, file che dimostra che il passo è già fatto; None = sempre)
PASSI = (
    ("pytest -q", None),
    ("scripts.make_datasets --repliche 10", "data/metadata.json"),
    # Canali, feature e kernel
    ("scripts.scenario_difficulty", "results/figures/threshold_tpr.png"),
    ("passi.13_error_maps", "results/figures/error_maps.png"),
    ("passi.16_explore_train", "results/train_feature_auc.csv"),
    ("passi.25_kernel_scale", "results/figures/kernel_matrices.png"),
    # Validation, poi test
    ("scripts.compute_scores --split val", "results/scores_val.npz"),
    ("scripts.analyze_scores --split val", None),
    ("scripts.compute_scores --split test", "results/scores_test.npz"),
    ("scripts.analyze_scores --split test", None),
    ("scripts.make_figures --split test", None),
)


def main():
    inizio = time.perf_counter()
    # Agg: le figure si salvano senza aprire finestre
    ambiente = os.environ | {"MPLBACKEND": "Agg"}
    for i, (comando, prodotto) in enumerate(PASSI, start=1):
        titolo = f"[{i}/{len(PASSI)}] {comando}"
        if prodotto and Path(prodotto).exists():
            print(f"{titolo}: saltato, {prodotto} esiste già", flush=True)
            continue
        print(f"\n{titolo}", flush=True)
        t0 = time.perf_counter()
        esito = subprocess.run([sys.executable, "-m", *comando.split()], env=ambiente)
        if esito.returncode != 0:
            raise SystemExit(f"Passo fallito: {comando}")
        print(f"    fatto in {time.perf_counter() - t0:.0f} s", flush=True)
    print(f"\nTutto rigenerato in {(time.perf_counter() - inizio) / 60:.1f} minuti.")


if __name__ == "__main__":
    main()