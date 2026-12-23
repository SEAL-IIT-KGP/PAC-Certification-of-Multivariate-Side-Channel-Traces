# bayes_oracle

Synthetic traces whose best possible (Bayes) success rate is known exactly, so the BI of a model suite can be compared with the truth. The [Table 11 instructions](../docs/TABLE11.md) give the settings for both rows of the full version's synthetic table.

## Files

| File | Purpose |
|---|---|
| `gaussian_oracle_suite.py` | each bit of the key byte leaks through its own Gaussian channel; the Bayes-optimal attacker is known in closed form |
| `bayes_oracle_synthetic.py` | masked oracle with a width and receptive-field sweep of MLP attackers |

## Run

The Gaussian run needs only `requirements.txt` and no data (about 20 seconds):

```bash
python -m bayes_oracle.gaussian_oracle_suite \
    --amplitude 3.0 --sigma 1.0 \
    --n-train 102400 --n-attack 100000 --n-seeds 3 \
    --output-dir results/bayes_gaussian_oracle_suite
python -m paper_results.table11_masked_oracle
```

Level A of `paper_results/` runs both commands. The masked run takes about 30 seconds on a recent CPU. Its generic script defaults are for a different signal level; the wrapper sets the Table 11 values explicitly.

## Outputs

The Gaussian command writes `gaussian_oracle_suite_rows.csv` (one row per seed and model), `gaussian_oracle_suite_summary.csv` (Bayes reference and suite), and `figures/gaussian_oracle_suite_bi.{pdf,png}` under its output directory. The masked Table 11 command writes its per-seed rows and summary under `results/paper_results/masked_oracle/`.
