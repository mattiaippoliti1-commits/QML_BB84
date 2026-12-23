# BB84 + QML: detecting intercept-resend attacks

Simulation of the BB84 quantum key distribution protocol with an
intercept-resend eavesdropper (Eve), used to compare the classical detector, a
threshold on the quantum bit error rate (QBER), with a support vector machine
(SVM) based on a quantum kernel.

Exam project for the *Quantum and Post-Quantum Computing* course.

**Research question.** Can a Quantum Machine Learning (QML) model detect an
attack better than a QBER threshold, at the same false-alarm rate?

**Answer.**

- **Burst noise: yes.** With 5% of the qubits intercepted and a 1% false-alarm
  rate, the QML model detects about 40% of the attacks; the threshold detects
  6% or less.
- **Independent (i.i.d.) noise: no.** No model beats the threshold, as expected
  from the Neyman-Pearson lemma.
- **It is not a quantum advantage.** A classical RBF kernel on the same features
  performs equivalently. The gain comes from the features, which describe where
  the errors fall and not only how many there are.

## Results

Attacks detected (true positive rate, TPR) on the test set at a nominal 1% false
positive rate (FPR). Mean over 10 replicas; `f` is the fraction of qubits
intercepted by Eve.

| Noise | f | QBER threshold | Logistic regression | RBF SVM | Quantum SVM |
|---|---|---|---|---|---|
| i.i.d., fixed | 0.05 | 0.407 | 0.384 | 0.400 | 0.392 |
| i.i.d., fixed | 0.10 | 0.931 | 0.920 | 0.926 | 0.922 |
| i.i.d., variable | 0.05 | 0.116 | 0.112 | 0.107 | 0.106 |
| i.i.d., variable | 0.10 | 0.370 | 0.364 | 0.352 | 0.350 |
| Bursts, fixed | 0.05 | 0.058 | 0.380 | 0.402 | 0.406 |
| Bursts, fixed | 0.10 | 0.246 | 0.916 | 0.919 | 0.920 |
| Bursts, variable | 0.05 | 0.029 | 0.315 | 0.401 | 0.387 |
| Bursts, variable | 0.10 | 0.083 | 0.880 | 0.904 | 0.906 |

The main comparisons were fixed in the
[analysis plan](docs/analysis_plan.md) before opening the test set. They use
burst noise and `f = 0.05`:

| Comparison | Noise | TPR difference | 95% CI | Verdict |
|---|---|---|---|---|
| Quantum SVM − QBER threshold | Bursts, fixed | +0.349 | [+0.325, +0.372] | better |
| Quantum SVM − QBER threshold | Bursts, variable | +0.358 | [+0.317, +0.399] | better |
| Quantum SVM − RBF SVM | Bursts, fixed | +0.004 | [−0.007, +0.015] | equivalent |
| Quantum SVM − RBF SVM | Bursts, variable | −0.014 | [−0.034, +0.007] | equivalent |

Intervals are Student's t on paired differences over 10 replicas. "Equivalent"
means that the whole interval lies within ±0.05 TPR, not that the two methods
are identical.

Full tables: [summary_test.csv](results/summary_test.csv) and
[comparisons_test.csv](results/comparisons_test.csv).

## Quick start

Requires Python 3.13. All commands are run from the repository root.

```bash
python3 -m venv .qml
source .qml/bin/activate
pip install -r requirements.txt

python3 -m pytest                       # run the test suite
python3 -m scripts.run_all              # regenerate data, results and figures
python3 -m passi.12_ge_channel_session  # run a single step-by-step script (no .py)
```

A full run takes about 20–30 minutes on two CPU cores. Figures are saved in
`results/figures/`.

## How it works

### Simulated session

1. Alice sends 4000 qubits. Eve intercepts each one with probability `f`,
   measures it in a random basis and resends it.
2. The channel flips each bit with probability `q_t`.
3. After sifting, about 2000 bits remain. Alice and Bob compare 1000 of them in
   public.

The expected QBER is `q̄ + f(1 − 2q̄)/4`, where `q̄` is the mean channel noise. The
simulator is checked against this formula and against Qiskit circuits.

Each session returns two separate objects:

- `Pubblico`: what Alice and Bob reveal. It is the **only** input a detector may
  use.
- `Nascosto`: simulation ground truth (intercepted qubits, channel states). It
  is used for tests and analysis, never as a feature.

### Channels

- **i.i.d.**: every bit has the same error probability.
- **Bursts**: a two-state Gilbert-Elliott model (`ge` in the code) that groups
  the errors.

Both have the **same mean QBER**, so they differ only in how the errors are
arranged. Each one comes in two versions: *fixed* (`q̄` = 3%) and *variable* (`q̄`
drawn between 1% and 5% for every session).

### Features

| Name in the code | Meaning |
|---|---|
| `qber` | fraction of errors in the public sample |
| `dispersione` | how clustered the errors are: about 1 if independent, higher with bursts |
| `qber_fondo` | error rate in the quieter half of the session |

### Detectors

- **QBER threshold**: uses `qber` only.
- **Logistic regression** and **RBF SVM**: classical models on the three
  features.
- **Quantum SVM**: each feature is encoded in one qubit. The kernel
  `k(x, x') = |⟨ψ(x)|ψ(x')⟩|²` measures the similarity of two sessions and is
  passed to a classical SVM. A version without entanglement is used as a control.

### Evaluation

| Split | Sessions per class | Used for |
|---|---|---|
| Train | 300 (of 1000 generated) | fitting, 5-fold cross-validation |
| Validation | 2000 | alarm threshold, from sessions without Eve |
| Test | 2000 | final results |

One model is trained for each noise type, on a mix of `f` = 0.05, 0.10 and 0.20.
The learned models all use the same training sessions. The procedure is
repeated on 10 independent replicas.

## Repository structure

```
configs/scenarios.yaml   noise parameters and scenario grid
docs/analysis_plan.md    analysis plan, written before opening the test set
src/
  bb84.py                BB84 simulator: Alice, Eve, channel, Bob, sifting
  channels.py            i.i.d. and Gilbert-Elliott channels
  scenari.py             scenario grid loader
  features.py            features extracted from the public sample
  dataset.py             seeds, dataset generation and loading
  baselines.py           QBER threshold, logistic regression, RBF SVM
  qml.py                 feature map, quantum kernel, quantum SVM
  evaluate.py            threshold calibration, bootstrap, confidence intervals
scripts/
  run_all.py             full pipeline
  make_datasets.py       simulate the sessions and save their features
  scenario_difficulty.py how hard each scenario is for the threshold
  validation_table.py    model comparison on the validation set
  compute_scores.py      train the models and save one score per session
  analyze_scores.py      result tables, confidence intervals, verdicts
  make_figures.py        final figures
passi/                   step-by-step scripts that build and check each part
tests/                   pytest test suite
results/                 generated; only the two test tables are committed
```

File names are in English; identifiers and comments in the code are in Italian.

## Reproducibility

- All random numbers come from fixed seeds. Training, validation and test data
  use different ones.
- Models, features and parameter grids were frozen before the test set was
  opened, at the commit tagged `pre-test`. Later runs only reproduce the same
  results.
- `run_all` skips long steps whose output already exists. To start from scratch,
  delete `data/` and the `.npz` files in `results/`.
- After a full run, `git diff results/` shows any difference from the committed
  tables. Changes of about 0.0002 are expected on a different CPU, because of
  floating-point rounding in the SVM solver.

## Limitations

- All data are simulated, and the channel parameters do not come from a real
  device.
- Eve intercepts qubits at random. An attacker who concentrates the
  interceptions in bursts could be harder to detect and was not tested.
- Each model knows the noise type and is evaluated on the same values of `f`
  used for training.
- The quantum kernel is simulated exactly, with 3 qubits and a single feature
  map. The results say nothing about quantum hardware or quantum kernels in
  general.
- Both kernel SVMs can miss some strong attacks (`f = 0.20`), because their score
  does not always increase with the number of errors.
- The detector flags anomalies. It does not replace the BB84 security proofs or
  the QBER limit used to decide whether a key is safe.

## References

- C. H. Bennett, G. Brassard, *Quantum cryptography: Public key distribution and
  coin tossing*, 1984. [arXiv:2003.06557](https://arxiv.org/abs/2003.06557)
- P. W. Shor, J. Preskill, *Simple Proof of Security of the BB84 Quantum Key
  Distribution Protocol*, 2000.
  [arXiv:quant-ph/0003004](https://arxiv.org/abs/quant-ph/0003004)
- V. Havlíček et al., *Supervised learning with quantum-enhanced feature spaces*,
  Nature 567, 2019. [arXiv:1804.11326](https://arxiv.org/abs/1804.11326)

## Author

Mattia Ippoliti