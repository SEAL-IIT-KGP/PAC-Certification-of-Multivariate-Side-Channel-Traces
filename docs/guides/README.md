# Guides

The PDFs below are ready to read. Each covers one folder: what it shows, what you need, the commands, and the terminal output you should see. Most recorded commands ran in Docker on a Linux workstation (x86-64, CPU only); guide 12 uses the optional GPU image. The new Level A and masked-oracle summaries were recorded in local CPU runs. The other commands also passed every check in Docker on a Mac (Apple M3 Pro); guide 00 lists the times on both.

| Guide | Folder |
|---|---|
| [00_start_here.pdf](00_start_here.pdf) | overview, hardware, setup, downloads |
| [01_paper_results.pdf](01_paper_results.pdf) | `paper_results/`: Levels A to D |
| [02_bayes_oracle.pdf](02_bayes_oracle.pdf) | `bayes_oracle/` |
| [03_bi_suite_8datasets.pdf](03_bi_suite_8datasets.pdf) | `bi_suite_8datasets/` |
| [04_bi_scope_certificates.pdf](04_bi_scope_certificates.pdf) | `bi_scope_certificates/` |
| [05_epi_comparison.pdf](05_epi_comparison.pdf) | `epi_comparison/` |
| [06_multibyte_composition.pdf](06_multibyte_composition.pdf) | `multibyte_composition/` |
| [07_dimension_stability.pdf](07_dimension_stability.pdf) | `dimension_stability/` |
| [08_locality_diagnostics.pdf](08_locality_diagnostics.pdf) | `locality_diagnostics/` |
| [09_attacker_scope_diagnostics.pdf](09_attacker_scope_diagnostics.pdf) | `attacker_scope_diagnostics/` |
| [10_model_training.pdf](10_model_training.pdf) | `model_training/` |
| [11_core_datasets_scripts.pdf](11_core_datasets_scripts.pdf) | `core/`, `datasets/`, `scripts/`, `docs/` |
| [12_gpu_docker.pdf](12_gpu_docker.pdf) | optional: training the Transformer models again with the GPU image |

## Rebuilding the guides

All build inputs are under `build/`. From the repository root, run `bash docs/guides/build/tools/build_pdf.sh` to rebuild every PDF, or append a guide number such as `02` to rebuild one. The script writes PDFs directly into `docs/guides/`.

| Path | Role |
|---|---|
| `build/chapters/*.md` | guide sources |
| `build/tools/render_pdf.sh` | shared font, page, and table style for the guides and combined results PDF |
| `build/transcripts/<guide>/<step>.txt` | recorded terminal output embedded in the chapters |
| `build/tools/plans.py`, `build/tools/record.py <guide> --mode docker` | commands and the recorder (`--only STEP`, `--force`) |
| `build/tools/compact_transcripts.py` | shortens recorded output for the page |
| `build/images/`, `build/tools/collect_figures.sh` | figures shown in the guides, copied from `results/` |
| `build/tools/check_margins.py` | checks that no line runs off a page |
