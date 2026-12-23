# BB84 + QML: detecting intercept-resend attacks

Simulation of the BB84 quantum key distribution protocol with an
intercept-resend eavesdropper, used to compare a classical QBER-threshold
detector with a Quantum Machine Learning classifier.

**Research question.** Can a QML model detect an attack on a quantum key
distribution session better than a threshold on the quantum bit error rate
(QBER), at the same false-alarm rate?

## Setup

Requires Python 3.13.

```bash
python3 -m venv .qml
source .qml/bin/activate
pip install -r requirements.txt
```

## Usage

All commands are run from the repository root.

```bash
python3 -m scripts.run_all             # regenerate data, results and figures
python3 -m pytest                      # run the whole test suite
python3 -m passi.12_ge_channel_session # run a step-by-step script (no .py)
```

## Repository structure

```
docs/
  analysis_plan.md     analysis plan, written before opening the test set
configs/
  scenarios.yaml       scenario grid (noise, f, n)
src/
  bb84.py              BB84 simulator: Alice, Eve, channel, Bob, sifting, public sample
  channels.py          channel models: i.i.d. and Gilbert-Elliott (burst noise)
  scenari.py           scenario grid loader
  features.py          features extracted from the public sample
  dataset.py           deterministic seeds, train/val/test loading
  baselines.py         QBER threshold, logistic regression, RBF-kernel SVM
  qml.py               3-qubit feature map, quantum kernel, SVM
  evaluate.py          threshold calibration, bootstrap, confidence intervals
scripts/
  run_all.py           full pipeline
  make_datasets.py     simulate all sessions and save their features
  compute_scores.py    train the models and save one score per session
  analyze_scores.py    result tables, confidence intervals, verdicts
  make_figures.py      final figures
tests/                 pytest test suite
passi/                 step-by-step scripts that build and check each part
results/               generated; only the two final test tables are committed
```

## Model

**Session.** Alice sends `N` qubits. Eve intercepts each one with
probability `f` and measures it in a random basis. The channel then flips
each bit with probability `q_t`. After sifting, Alice and Bob compare a public
sample of `n_pub` bits.

**Public vs hidden data.** Each simulated session returns two objects:

- `Pubblico`: what Alice and Bob reveal (positions, bases, errors of the
  public sample). It is the **only** input a detector may use.
- `Nascosto`: simulation ground truth (intercepted qubits, all sifted errors,
  channel states). Used for tests and analysis only, never as a feature.

**Channel models.** Both produce a per-slot flip probability `q_t`:

- *i.i.d.*: `q_t = q` for every slot.
- *Gilbert-Elliott*: a two-state Markov chain (good state G, bad state B)
  producing bursts of errors. It is parametrised by the mean QBER `q̄`, the
  fraction of time in B `π_B`, the error rate in G `e_G` and the mean burst
  length `L_B`, so that it can be calibrated to the **same mean QBER** as the
  i.i.d. channel: the two channels differ only in how errors are arranged.

**Expected QBER** with attack fraction `f`: `q̄ + f(1 − 2q̄)/4`.

## Results

Test set, `f = 0.05`, difference in true positive rate (TPR) at a nominal 1%
false positive rate, mean over 10 replicas with 95% t confidence interval.

| Comparison | Noise | TPR difference | 95% CI |
|---|---|---|---|
| Quantum kernel − QBER threshold | Gilbert-Elliott, fixed | +0.349 | [+0.325, +0.372] |
| Quantum kernel − QBER threshold | Gilbert-Elliott, variable | +0.358 | [+0.317, +0.399] |
| Quantum kernel − RBF kernel | Gilbert-Elliott, fixed | +0.004 | [−0.007, +0.015] |
| Quantum kernel − RBF kernel | Gilbert-Elliott, variable | −0.014 | [−0.034, +0.007] |

With burst noise the QML model detects far more attacks than the QBER
threshold, but a classical RBF kernel on the same features is equivalent
within ±0.05: **the gain is not a quantum advantage**. With i.i.d. noise no
model beats the threshold, as expected from the Neyman-Pearson lemma.

The quantum kernel is simulated exactly on a classical computer: these results
say nothing about performance on quantum hardware.

## Reproducibility

`python3 -m scripts.run_all` rebuilds everything from the seeds. Long steps are
skipped when their output already exists. The committed test tables are the
reference: after a full run, `git diff results/` shows any difference. Changes
of about 0.0002 are expected on a different CPU (floating-point rounding in the
SVM solver). A full run takes about 20 minutes on two CPU cores.

Every session gets its own random generator, derived from a master seed with
`numpy.random.SeedSequence.spawn`. The same seed always gives the same
sessions. Training, validation and test data use different seeds. The test set
was opened once, at the commit tagged `pre-test`.