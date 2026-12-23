---
title: "bayes_oracle: a test case where the right answer is known"
---

# What this folder shows

With real traces, nobody knows the best possible success rate, so there is no way to tell how close a certificate is to the truth. This folder builds artificial traces where the best possible success rate is known exactly, and compares the BI of a set of models with that true value.

- `gaussian_oracle_suite.py`: each of the eight bits of the key byte leaks through its own noisy channel. The best possible attacker and its success rate are known in closed form. The paper reports a true rate of 0.989577 and a measured suite rate of 0.989503. Level A runs this script and checks both numbers.
- `bayes_oracle_synthetic.py`: a second artificial case with masking. Its generic defaults use a different signal level from Table 11. The Table 11 command below sets the paper's signal level and checks the reported row on CPU.

# Before you start

Only `requirements.txt`. No data. The Gaussian run takes about twenty seconds; the masked Table 11 run takes about thirty seconds on a recent CPU.

# Run

See the options:

```bash
python -m bayes_oracle.gaussian_oracle_suite --help
```

```{.text transcript="transcripts/02_bayes_oracle/help.txt"}
```

Run with the paper's settings (they are also the defaults):

```bash
python -m bayes_oracle.gaussian_oracle_suite --amplitude 3.0 --sigma 1.0 \
    --n-train 102400 --n-attack 100000 --n-seeds 3 --output-dir results/bayes_gaussian_oracle_suite
```

```{.text transcript="transcripts/02_bayes_oracle/run.txt"}
```

```{.text transcript="transcripts/02_bayes_oracle/files.txt"}
```

```{.text transcript="transcripts/02_bayes_oracle/summary.txt"}
```

For the masked row of Table 11, run:

```bash
python -m paper_results.table11_masked_oracle
```

```{.text transcript="transcripts/02_bayes_oracle/table11.txt"}
```

The masked result above was recorded in a local CPU run.

# What to look for

The Gaussian summary reports known Bayes success `0.989577` and learned-suite success `0.989503`. The masked run checks known-posterior success `0.926401`, span-65 predictor success `0.925720`, and an oracle upper BI value of `0.910367` bits. Its success-rate gap is `0.00068`; the bit value has different units. See `docs/TABLE11.md` for the full settings and output paths.
