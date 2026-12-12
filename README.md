# Small-sample computational pathology model evaluation

**Version 1.1.0** · Fixed-score inference, algorithm-level uncertainty and ranking instability

This repository accompanies a methodological study of paired AUROC comparisons. It contains synthetic experiments, aggregate results for five gastric cancer endpoints and scripts for the rank analyses and figures.

## Reproduce the results

Use Python 3.10.20 in a fresh environment. Run the following from the repository root.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python reproducibility/run_synthetic_repro_demo.py
python reproduce_figures.py
python simulations/wp10_decision_framework.py --mode formal --out-dir replay
python verify.py
```

The demonstration uses synthetic data. The formal simulation uses 32 settings with 2,000 draws each. The verifier compares all 128 rule rows and 80 utility rows with the reference results. The plotting script writes Figures 2–5 and S1 to plots/.

To rebuild Tables S4 and S2 from partition-level AUROCs, run these commands from the root.

```sh
cd paired
python summarize.py
python rankings.py
```

Reference tables are in [data/aggregate_results](data/aggregate_results). The [reproducibility guide](REPRODUCIBILITY_MANIFEST.md) explains the estimands, input formats and controlled-data workflow.

## Changes since version 1.0.0

- All 19,900 pairs of rankings contribute to each mean Kendall coefficient for 200 evaluations.
- Table S4 compares fixed and tuned logistic regression, principal component analysis and a linear support vector machine on matched partitions.
- Table S3 distinguishes carrying the best challenger from carrying any challenger or one better than baseline.
- The latent-correlation plug-in approximation is identified separately from the original paired Hanley–McNeil procedure.

## Data and citation

Partition files contain aggregate AUROCs. Patient-level embeddings, outcomes and slides are excluded. Requests for controlled data should go to the corresponding author. Figure 1 is a separate overview supplied with the manuscript.

Use [CITATION.cff](CITATION.cff) to cite this version. The [original v1.0.0 archive](https://doi.org/10.5281/zenodo.25092256) used earlier scoring and ranking conventions.

Code is distributed under the [MIT license](LICENSE).
