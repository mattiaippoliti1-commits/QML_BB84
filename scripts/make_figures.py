"""Figure finali: ROC, TPR in funzione di f, confronti principali.

Uso (dalla cartella principale):
    python3 -m scripts.make_figures --split val
    python3 -m scripts.make_figures --split test

Legge results/scores_{split}.npz e i due CSV di analyze_scores;
scrive results/figures/{split}_*.png. Non addestra e non riapre nulla.
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.analyze_scores import terna
from scripts.compute_scores import VALORI_F
from src.evaluate import valuta_su_test

# Colore, tratto e nome fissi per metodo in tutte le figure
STILE = {
    "qber": ("#2a78d6", "-", "Soglia QBER"),
    "logistica": ("#eb6834", ":", "Logistica"),
    "rbf": ("#1baf7a", "-", "SVM RBF"),
    "quantum": ("#4a3aa7", "--", "SVM quantistica"),
}
TITOLI = {"iid_fisso": "i.i.d., rumore fisso", "iid_variabile": "i.i.d., rumore variabile",
          "ge_fisso": "Gilbert–Elliott, rumore fisso",
          "ge_variabile": "Gilbert–Elliott, rumore variabile"}
ORDINE = ("iid_fisso", "iid_variabile", "ge_fisso", "ge_variabile")   # i.i.d. sopra, GE sotto
GRIGIO = "#666666"
CARTELLA = Path("results/figures")


def pannelli():
    """Griglia 2x2, un pannello per tipo di rumore."""
    fig, assi = plt.subplots(2, 2, figsize=(9, 7.5), sharex=True, sharey=True)
    for ax, rumore in zip(assi.flat, ORDINE):
        ax.set_title(TITOLI[rumore], fontsize=11, loc="left")
        ax.grid(color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, 1.03)
    return fig, assi


def salva(fig, nome):
    CARTELLA.mkdir(parents=True, exist_ok=True)
    fig.savefig(CARTELLA / nome, dpi=200)
    plt.close(fig)
    print(f"Salvato {CARTELLA / nome}")


def figura_roc(punteggi, split, f=0.05):
    """ROC medie sulle repliche: a ogni FPR si media il TPR."""
    griglia = np.logspace(-3, 0, 61)[:-1]
    fig, assi = pannelli()
    for ax, rumore in zip(assi.flat, ORDINE):
        for m, (colore, tratto, nome) in STILE.items():
            curve = []
            for r in range(len(punteggi[f"{rumore}__{m}"])):
                _, h0, h1 = terna(punteggi, rumore, m, r, f)
                # La ROC descrive i punteggi: soglia e FPR sugli stessi H0 valutati
                curve.append([valuta_su_test(h0, h0, h1, x)[0] for x in griglia])
            ax.plot(np.r_[griglia, 1], np.r_[np.mean(curve, axis=0), 1],
                    color=colore, ls=tratto, lw=2, label=nome)
        ax.plot(np.r_[griglia, 1], np.r_[griglia, 1], color="#aaaaaa", lw=1, label="Caso")
        ax.axvline(0.01, color=GRIGIO, lw=0.8, ls=(0, (2, 3)))
        ax.set_xscale("log")
    for ax in assi[1]:
        ax.set_xlabel("FPR (scala logaritmica)")
    for ax in assi[:, 0]:
        ax.set_ylabel("TPR")
    assi[0, 0].text(0.0108, 0.96, "FPR 1%", fontsize=9, color=GRIGIO)
    fig.legend(*assi[0, 0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    salva(fig, f"{split}_roc.png")


def figura_tpr_f(split):
    """TPR a FPR 1% in funzione di f, con IC 95% tra repliche."""
    dati = {}
    with open(f"results/summary_{split}.csv", newline="") as file:
        for riga in csv.DictReader(file):
            if riga["metrica"] == "TPR@1%":
                dati[riga["rumore"], float(riga["f"]), riga["metodo"]] = [
                    float(riga[c]) for c in ("media", "ic_basso", "ic_alto")]
    fig, assi = pannelli()
    for ax, rumore in zip(assi.flat, ORDINE):
        for i, (m, (colore, tratto, nome)) in enumerate(STILE.items()):
            media, basso, alto = np.array([dati[rumore, f, m] for f in VALORI_F]).T
            x = np.array(VALORI_F) + (i - 1.5) * 0.0018   # piccolo sfalsamento: barre leggibili
            alto = np.minimum(alto, 1)                    # un TPR non supera 1
            ax.errorbar(x, media, yerr=[media - basso, np.maximum(alto - media, 0)],
                        color=colore, ls=tratto, lw=2, marker="o", ms=5, capsize=3, label=nome)
        ax.set_xticks(VALORI_F, ["0,05", "0,10", "0,20"])
    for ax in assi[1]:
        ax.set_xlabel("Frazione intercettata f")
    for ax in assi[:, 0]:
        ax.set_ylabel("TPR a FPR nominale 1%")
    fig.legend(*assi[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    salva(fig, f"{split}_tpr_vs_f.png")


def figura_confronti(split, margine=0.05):
    """Differenze di TPR dei confronti principali, con IC t e fascia di equivalenza."""
    with open(f"results/comparisons_{split}.csv", newline="") as file:
        righe = list(csv.DictReader(file))
    nomi = {"qber": "soglia QBER", "rbf": "SVM RBF"}
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.axvspan(-margine, margine, color="#e9e9e9", lw=0)
    ax.axvline(0, color=GRIGIO, lw=1)
    for i, riga in enumerate(righe):
        media, basso, alto = (float(riga[c]) for c in ("media", "t_basso", "t_alto"))
        ax.errorbar(media, i, xerr=[[media - basso], [alto - media]],
                    color=STILE["quantum"][0], marker="o", ms=7, lw=2, capsize=4)
        testo = f"{media:+.3f}  [{basso:+.3f}; {alto:+.3f}]".replace(".", ",")
        ax.annotate(testo, (max(alto, margine), i), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=9)
    ax.set_yticks(range(len(righe)), [f"Quantum − {nomi[r['b']]}\n{TITOLI[r['rumore']]}" for r in righe],
                  fontsize=9)
    ax.set_ylim(len(righe) - 0.5, -0.7)   # primo confronto in alto
    ax.set_xlim(-0.1, 0.62)
    ax.set_xlabel("Differenza di TPR a FPR 1%, f = 0,05 (IC 95%)\nFascia grigia: equivalenza pratica, ± 0,05")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    salva(fig, f"{split}_comparisons.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("val", "test"), default="val")
    split = parser.parse_args().split
    with np.load(f"results/scores_{split}.npz") as dati:
        punteggi = {nome: dati[nome] for nome in dati.files}
    figura_roc(punteggi, split)
    figura_tpr_f(split)
    figura_confronti(split)


if __name__ == "__main__":
    main()