"""Valutazione dei rivelatori: funziona con qualunque modello che dia un punteggio.

Convenzione: punteggio più alto = più sospetto. Allarme se punteggio > soglia.
"""
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy import stats

def calibra_soglia(punteggi_h0, fpr_target):
    """Soglia più bassa che produce al massimo fpr_target falsi allarmi su punteggi_h0."""
    punteggi_h0 = np.asarray(punteggi_h0, dtype=float)
    if punteggi_h0.ndim != 1 or punteggi_h0.size == 0:
        raise ValueError("servono punteggi H0 in un array 1D non vuoto")
    if not np.all(np.isfinite(punteggi_h0)):
        raise ValueError("punteggi non finiti (NaN o infinito)")
    if not 0 < fpr_target < 1:
        raise ValueError("fpr_target deve stare tra 0 e 1 (estremi esclusi)")

    # Quanti falsi allarmi ci possiamo permettere. Il + 1e-9 evita che
    # 0.29 * 100 = 28.999999999999996 diventi 28.
    k = int(np.floor(fpr_target * punteggi_h0.size + 1e-9))

    # In ordine decrescente, l'elemento di indice k ha al massimo k valori
    # strettamente maggiori di lui: è la soglia cercata.
    decrescenti = np.sort(punteggi_h0)[::-1]
    return float(decrescenti[k])

# Deprecato!!!!
# def tasso_allarmi(punteggi, soglia):
#     """Frazione di sessioni segnalate: è l'FPR se sono H0, il TPR se sono H1."""
#     return float(np.mean(np.asarray(punteggi) > soglia))


def calibra_soglia_randomizzata(punteggi_h0, fpr_target):
    """Soglia e probabilità gamma di allarme sul pareggio (punteggio == soglia).

    Con gamma l'FPR su punteggi_h0 è esattamente fpr_target anche se i
    punteggi sono discreti (test randomizzato di Neyman-Pearson).
    """
    punteggi_h0 = np.asarray(punteggi_h0, dtype=float)
    soglia = calibra_soglia(punteggi_h0, fpr_target)

    fpr_sopra = np.mean(punteggi_h0 > soglia)      # falsi allarmi già spesi
    massa_pareggio = np.mean(punteggi_h0 == soglia)  # mai zero: la soglia è uno dei punteggi
    gamma = (fpr_target - fpr_sopra) / massa_pareggio
    return soglia, float(np.clip(gamma, 0.0, 1.0))  # clip: solo arrotondamenti


def tasso_allarmi(punteggi, soglia, gamma=0.0):
    """Frazione (attesa) di sessioni segnalate: FPR se sono H0, TPR se sono H1.

    I punteggi uguali alla soglia contano gamma; con gamma = 0 non danno allarme.
    """
    punteggi = np.asarray(punteggi)
    return float(np.mean(punteggi > soglia) + gamma * np.mean(punteggi == soglia))


def metriche(punteggi_h0, punteggi_h1, fpr_target=(0.01, 0.05)):
    """Lista [TPR a ogni FPR richiesto..., AUC], con soglia calibrata su punteggi_h0."""
    valori = []
    for fpr in fpr_target:
        soglia, gamma = calibra_soglia_randomizzata(punteggi_h0, fpr)
        valori.append(tasso_allarmi(punteggi_h1, soglia, gamma))
    y = np.r_[np.zeros(len(punteggi_h0)), np.ones(len(punteggi_h1))]
    valori.append(float(roc_auc_score(y, np.r_[punteggi_h0, punteggi_h1])))
    return valori


def valuta_su_test(val_h0, test_h0, test_h1, fpr_target):
    """(TPR, FPR reale) sul test, con soglia calibrata sugli H0 del validation."""
    soglia, gamma = calibra_soglia_randomizzata(val_h0, fpr_target)
    return tasso_allarmi(test_h1, soglia, gamma), tasso_allarmi(test_h0, soglia, gamma)


def bootstrap_appaiato(punteggi, fpr_target, n_boot=2000, seed=0):
    """Ricampiona le sessioni e ricalcola TPR e FPR reale di ogni metodo.

    punteggi = {metodo: (val_h0, test_h0, test_h1)}, con le sessioni nello
    stesso ordine per tutti i metodi. Restituisce {metodo: array (n_boot, 2)}
    con colonne TPR e FPR reale. I modelli restano fissi.
    """
    gruppi = {m: [np.asarray(g, dtype=float) for g in terna]
              for m, terna in punteggi.items()}
    dimensioni = {tuple(len(g) for g in terna) for terna in gruppi.values()}
    if len(dimensioni) != 1:
        raise ValueError("i metodi devono avere punteggi sulle stesse sessioni")
    dimensioni = dimensioni.pop()

    rng = np.random.default_rng(seed)
    risultati = {m: np.empty((n_boot, 2)) for m in gruppi}
    for b in range(n_boot):
        # Indici estratti UNA volta per giro e usati da tutti i metodi: è l'appaiamento
        indici = [rng.integers(0, n, size=n) for n in dimensioni]
        for m, terna in gruppi.items():
            ricampionati = [g[i] for g, i in zip(terna, indici)]
            risultati[m][b] = valuta_su_test(*ricampionati, fpr_target)
    return risultati


def ic_t(differenze, livello=0.95):
    """(media, estremo basso, estremo alto): IC t di Student, un valore per replica."""
    d = np.asarray(differenze, dtype=float)
    if d.ndim != 1 or d.size < 2:
        raise ValueError("servono almeno 2 repliche in un array 1D")
    t = stats.t.ppf((1 + livello) / 2, df=d.size - 1)
    margine = t * d.std(ddof=1) / np.sqrt(d.size)
    return float(d.mean()), float(d.mean() - margine), float(d.mean() + margine)


def verdetto(basso, alto, margine=0.05):
    """Applica all'IC di una differenza le regole di docs/analysis_plan.md."""
    diverso = basso > 0 or alto < 0
    equivalente = -margine <= basso and alto <= margine
    if diverso and equivalente:
        return "differenza reale ma trascurabile"
    if diverso:
        return "migliore" if basso > 0 else "peggiore"
    return "equivalenti" if equivalente else "inconcludente"