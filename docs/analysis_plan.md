# Piano di analisi (scritto prima di aprire il test set)

## Protocollo
- 10 repliche, 4 tipi di rumore, f in {0,05; 0,10; 0,20}, n = 1000.
- Metodi: soglia QBER, logistica, SVM RBF, SVM quantistica,
  SVM quantistica senza entanglement.
- Iperparametri: CV sul train. Soglia (randomizzata): H0 del validation.
- Sul test: TPR, FPR reale, AUC. Il test si usa una volta sola.

## Confronti principali (f = 0,05, FPR nominale 1%, ge_fisso e ge_variabile)
1. Quantum - QBER: risponde alla domanda di ricerca.
2. Quantum - RBF: il vantaggio è della parte quantistica?
Tutto il resto è secondario e descrittivo.

## Incertezza
- Principale: IC 95% t di Student sulle differenze appaiate per replica.
- Secondaria: bootstrap appaiato (2000 ricampionamenti) a modelli fissi,
  su H0 del validation, H0 del test e H1 del test.
- Nessuna correzione per confronti multipli: gli IC sono al 95% ciascuno.

## Regole di decisione (sull'IC principale)
- IC tutto sopra 0: il quantum è migliore; tutto sotto 0: è peggiore.
- IC tutto dentro [-0,05; +0,05]: equivalenti ai fini pratici.
- Le due cose insieme: differenza reale ma trascurabile.
- Nessuna delle due: risultato inconcludente, da dichiarare così.

## Impegni
- Nessuna modifica a modelli, feature o griglie dopo l'apertura del test.
- Se un bug obbliga a rieseguire, lo si dichiara.
- Il difetto noto a f = 0,20 (attacchi estremi persi) si riporta, non si corregge.
- Il margine 0,05 e le 10 repliche sono stati scelti dopo aver visto il
  validation, ma prima del test.