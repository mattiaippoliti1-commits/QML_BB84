"""Passo 29: il bootstrap appaiato su punteggi finti, dove la verità è nota.

Due rivelatori A e B di pari qualità guardano le stesse sessioni: i loro
punteggi hanno una parte comune (la sessione) e una propria (il modello).
"""
import numpy as np

from src.evaluate import bootstrap_appaiato, valuta_su_test

N = 2000          # sessioni per gruppo, come nel progetto
FPR = 0.01
SPOSTAMENTO = 2.0  # quanto Eve alza il punteggio


def sessioni(rng):
    """Punteggi {A, B}, ognuno con la terna (val_h0, test_h0, test_h1)."""
    terne = {"A": [], "B": []}
    for media in (0, 0, SPOSTAMENTO):
        comune = rng.normal(size=N)
        for m in terne:
            terne[m].append(media + 0.95 * comune + np.sqrt(1 - 0.95**2) * rng.normal(size=N))
    return terne


# 1) Bootstrap: un solo esperimento, ricampionato
terne = sessioni(np.random.default_rng(0))
ris = bootstrap_appaiato(terne, FPR, n_boot=2000, seed=1)
altro = bootstrap_appaiato(terne, FPR, n_boot=2000, seed=2)   # indici diversi
tpr_a, tpr_b = ris["A"][:, 0], ris["B"][:, 0]
print("Dev. std stimata dal bootstrap")
print(f"  TPR di A                : {tpr_a.std(ddof=1):.4f}")
print(f"  A - B, stessi indici    : {(tpr_a - tpr_b).std(ddof=1):.4f}")
print(f"  A - B, indici diversi   : {(tpr_a - altro['B'][:, 0]).std(ddof=1):.4f}")
basso, alto = np.percentile(tpr_a - tpr_b, [2.5, 97.5])
print(f"  IC 95% di A - B         : [{basso:+.3f}; {alto:+.3f}]")

# 2) Verità: 2000 esperimenti nuovi, possibile solo perché i dati sono finti
rng = np.random.default_rng(3)
veri = []
for _ in range(2000):
    t = sessioni(rng)
    veri.append([valuta_su_test(*t[m], FPR)[0] for m in ("A", "B")])
veri = np.array(veri)
print("Dev. std vera (esperimenti ripetuti)")
print(f"  TPR di A                : {veri[:, 0].std(ddof=1):.4f}")
print(f"  A - B                   : {(veri[:, 0] - veri[:, 1]).std(ddof=1):.4f}")