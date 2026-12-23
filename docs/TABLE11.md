# Table 11: synthetic oracle runs

Table 11 of the full version contains two different synthetic experiments. Both use generated data, so neither needs a trace download. Level A runs the two commands below and checks their reported values.

## Gaussian byte oracle

`python -m bayes_oracle.gaussian_oracle_suite --output-dir results/paper_results/gaussian_oracle` generates the known Bayes success and learned Gaussian-template success. Level A checks their three-seed means against `0.989577` and `0.989503`. The command uses the script's default amplitude `3.0`, noise scale `1.0`, 102,400 training records, and 100,000 evaluation records.

## Masked locality oracle

Run `python -m paper_results.table11_masked_oracle`. This CPU-only command uses signal amplitude `6.0`, noise scale `1.0`, a separation of `64` samples, one planted pair, 30,000 generated records, a 10,000-record evaluation set, five seeds, and a receptive field of `65`. It uses the span-65 predictor and skips the optional neural width sweep. Outputs go to `results/paper_results/masked_oracle/`.

The check compares four quantities: mean known-posterior success `0.926401`, mean empirical success of the span-65 predictor `0.925720`, their success-rate gap `0.00068`, and the oracle family's upper BI value `0.910367` bits. The last quantity is in bits; it is not a success probability. The printed gap comes from the two success rates, not from subtracting the bit value.

Calling `bayes_oracle.bayes_oracle_synthetic` with its generic defaults uses amplitude `1.5` and produces a different experiment. Use the command above for Table 11. It requires only `requirements.txt` and works on CPU, including Apple Silicon; the optional neural width sweep has separate dependencies and is not part of this table-row check.
