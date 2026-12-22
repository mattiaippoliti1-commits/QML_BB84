"""Passo 17: soglia sul QBER nel canale i.i.d. fisso, calcolata in modo esatto.

Sotto H0 gli errori su n bit pubblici sono Binomiale(n, q).
Sotto H1 sono Binomiale(n, q + f(1 - 2q)/4).
"""
#   H0 è il QBER di fondo (rumore del canale), f è la frazione di bit intercettati da Eve.
#   H1 è il QBER atteso sotto attacco: q + f(1 - 2q)/4. Il termine (1 - 2q)/4 deriva dal fatto
#   che Eve introduce errori solo quando misura nel base sbagliato, e la probabilità di errore condizionata è 1/4.

from scipy.stats import binom

n = 1000
q = 0.03

for fpr_target in (0.01, 0.05):
    # Più piccolo k con P(errori > k) <= fpr_target
    k = int(binom.ppf(1 - fpr_target, n, q))
    fpr = binom.sf(k, n, q)  # sf(k) = P(errori > k)
    print(f"\nFPR richiesto {fpr_target:.0%}: allarme se errori > {k} "
          f"(QBER > {k / n:.3f}), FPR reale {fpr:.4f}")

    for f in (0.05, 0.10, 0.20):
        q_eve = q + f * (1 - 2 * q) / 4
        tpr = binom.sf(k, n, q_eve)
        print(f"  f = {f:.2f}: QBER atteso {q_eve:.4f}, TPR {tpr:.3f}")