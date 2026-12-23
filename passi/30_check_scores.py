"""Passo 30: i punteggi salvati ridanno la tabella della Fase 5?

Confronta results/scores_val.npz con results/validation_models.csv.
Usa solo il validation: qui la soglia è calibrata e valutata sugli stessi H0.
"""
import csv

import numpy as np

from scripts.compute_scores import GRUPPI, VALORI_F
from src.dataset import etichetta_f
from src.evaluate import metriche, valuta_su_test

METRICHE = ("TPR@1%", "TPR@5%", "AUC")
punteggi = np.load("results/scores_val.npz")

# 1) Ogni riga del CSV della Fase 5 va ritrovata partendo dai punteggi
scarti = []
with open("results/validation_models.csv", newline="") as file:
    for riga in csv.DictReader(file):
        P = punteggi[f"{riga['rumore']}__{riga['metodo']}"][int(riga["replica"])]
        h0 = P[GRUPPI.index("val_h0")]
        h1 = P[GRUPPI.index(f"h1_{etichetta_f(float(riga['f']))}")]
        nuovo = metriche(h0, h1)[METRICHE.index(riga["metrica"])]
        scarti.append(abs(nuovo - float(riga["valore"])))
diverse = sum(s > 1e-6 for s in scarti)
print(f"Righe confrontate: {len(scarti)}, diverse: {diverse}, scarto massimo: {max(scarti):.1e}")

# 2) Sul validation l'FPR reale deve essere esattamente quello nominale
fpr = [valuta_su_test(P[0], P[1], P[2], 0.01)[1]
       for nome in punteggi.files for P in punteggi[nome]]
print(f"FPR reale a 1% nominale: da {min(fpr):.4f} a {max(fpr):.4f}")

# 3) Forma e valori
print("Forme:", {punteggi[nome].shape for nome in punteggi.files})
print("Tutti finiti:", all(np.isfinite(punteggi[nome]).all() for nome in punteggi.files))