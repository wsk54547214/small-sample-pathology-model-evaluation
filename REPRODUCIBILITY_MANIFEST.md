# Guide to the data

- Figure 1 is the separately supplied overview illustration. Panel a uses A minus B for both schematic contrasts. The algorithm results and panel b use B minus A. The plotting script regenerates Figures 2–5 and S1.
- Figure 2 uses type1_error_calibration, power_results and multiplicity_calibration. Panel c uses N = 200, within-class correlation 0.60, the global null and paired DeLong tests.
- Figure 3 uses bootstrap_component_comparison and crossed_variance_anova_50k. Panel a uses the symmetric null, prevalence parameter 0.50 and the moderate correlation setting. In wp06_bb_oracle_truth, Mean_Score_Corr gives the observed mean fitted-score correlation. For asymmetric models, Null means no additional predictive signal. Alt06 identifies a simulation setting with additional signal. These labels do not specify the expected difference in algorithm performance.
- Figure 4 uses Table_S1. The archived analysis script is simulations/wp16_05_bootstrap_audit.py.
- Figure 5 uses Table_S2. Use the paired directory for the updated all-pairs rank analysis. Mean_AUROC_Leader_Encoder and Mean_AUROC_Rank2_Encoder are ordered by mean AUROC. Most_Frequent_Top1_Encoder uses win counts. The paired comparisons use the same full-cohort partitions as Figure 5. Individual patient embeddings and labels can be requested from the corresponding author.
- Figure S1 uses data/aggregate_results/Table_S3_RuleD_Decision_Matrix.csv (Table S3) and run/wp10_cost_penalty_utility_matrix.csv. Each curve averages two scenarios at correlation 0.60. Panel c uses D minus the greater utility of B and C, multiplied by 100.
- The fixed-score difference is A minus B. For the algorithm and crossed variance analyses it is B minus A. In the decision simulation all gains compare the challenger with the baseline.

## Decision analysis

Each of the 32 settings has 2,000 simulations shared across four rules. The Seed column gives the generator seed per setting. Each draw perturbs the same simulated patient scores. Rule B averages five perturbed AUROCs. The older label RepeatedCV5 refers to this procedure.

The four actions are mutually exclusive. Adoption and retention carry one challenger forward. Withholding rank and preferring the baseline carry none. Best_Challenger_Carried_Pct requires the true highest AUROC. Better_Than_Baseline_Carried_Pct requires a strict gain over the baseline. Any_Challenger_Carried_Pct counts all adoptions and retentions. Best and better outcomes are undefined in S1 and S2 and left empty. False_Superiority_Claim_Pct records the adoption of a challenger in S1 or S2. For A and B this is an operational selection error. These rules do not test a null hypothesis.

The utility table averages the four scenarios equally. It uses the true AUROC of the carried challenger or the baseline if none was carried, subtracts 0.72, then subtracts the adoption cost times the adoption rate and the false-adoption penalty times the false-adoption rate. Retention has no explicit validation cost. Utility is illustrative.

Code is distributed under the MIT license. The environment pins apply to the decision simulation, plots and paired analysis in this release.


## Paired full-cohort analysis (Table S4)

Open the paired directory and run:

    python summarize.py
    python rankings.py

The script reconstructs Table_S4.csv from partition_auroc.csv. Each row of the input holds four pooled out-of-fold AUROCs for one endpoint, encoder and zero-based repeat. No patient-level observations are included. Match the resulting file against Additional file 6. The 200 evaluations share the same patients at each endpoint. Their variability describes sensitivity to partitions.

### Alternative specifications

M0 uses native features and tunes L2 logistic regression by mean inner-fold log loss. M1 fixes C at 1 with the same preprocessing. M2 fits principal component analysis on standardized training features, retains the first 32 unwhitened components and tunes logistic regression as in M0. The train-only eigendecomposition of the linear Gram matrix yields the PCA scores. M3 fits a linear support vector machine using a precomputed linear kernel of standardized features. It selects C by mean validation hinge loss and pools signed decision scores. Its margins can differ in scale across folds. M3 changes the fitting and tuning losses and score scale together. For M0 and M2 we clip validation probabilities to [0.000001, 0.999999] for tuning. We pool unmodified test probabilities for logistic regression.

For each tuned fit the grid is 0.001, 0.01, 0.05, 0.1, 0.5, 1, 5, 10. The first minimizer wins. All transformations are fitted on the corresponding training partition. Repeat r uses shuffled stratified five-fold splits with seed 20261523 + r. Outer fold f uses shuffled stratified three-fold splits with seed 20261523 + 10r + f. All models share the outer splits and all tuned models share the inner splits.

### Columns

Means average 200 pooled AUROCs per encoder. Mean_AUROC_Gap subtracts the second highest mean from the highest. Win_Pct gives the percentage of repeats won by the most frequent winner. Wins columns give counts. We resolve exact within-repeat ties by the encoder order in design.json, as in Table S2. Tied_First_Partitions counts repeats with a tie for first place. Winner_Change_vs_M0_Pct is the percentage of repeats in which the selected encoder differs from M0 on the same partition. Mean_Kendall_Tau compares complete rankings for the same 19,900 unordered pairs as Table S2. The mean leader can differ from the most frequent winner.

### Refitting with controlled data

Obtain authorized access to the frozen patient data from the corresponding author. In a fresh paired directory place one NumPy archive per endpoint at inputs/<endpoint>.npz using the endpoint names in design.json. Order rows by the study patient key within each eligible cohort. Use the same order for every encoder and outcome. The y array contains binary integer labels. The four float64 matrices are keyed by the encoder names in design.json and have 512, 768, 1536 and 2560 columns in that order. Each row represents one patient's pooled 512-patch embedding. Expected positive/total counts are Ki-67 87/196, Lauren 81/168, LNM 124/194, LVI 106/191 and PNI 120/194.

Use a fresh copy to preserve the supplied partition summaries. From paired run:

    python paired.py 4
    python summarize.py --cells

The argument 4 specifies worker processes. Completed cells are cached for resumption. Start with an empty cells directory if data, code or software versions change. Numerical differences near tied scores or tuning losses can affect rankings across computing environments.


## Learning curves and rank agreement

In paired, run python summarize.py followed by python rankings.py. The first script reconstructs Table S4. The second script reconstructs Table S2 using the same full-cohort results plus subset_auroc.csv. The latter contains four aggregate AUROCs per partition, one per encoder, for sizes 50, 75, 100 and 150. M0 counts all positive-negative pairs directly with half credit for equal predictions. ByPositive records the equivalent average over positive patients for numerical verification. Both tables use M0 to avoid breaking ties through differences in summation order. precision.csv supplies the conditional DeLong widths and descriptive rejection frequencies, which require patient-level predictions to estimate. Ranks use stable descending order. Each mean Kendall coefficient averages all 200 × 199 / 2 comparisons of four-encoder rankings within a setting. These comparisons share evaluations.

With controlled inputs as described above, run python subsets.py 4 from paired to recompute the smaller samples. Use a fresh directory without cached chunks. For each size in ascending order (index j starting at zero), the seed is 20261123 + 100j. Each repeat uses a stratified subset drawn without replacement, a shared five-fold partition, and three-fold tuning inside each training fold. The program stores only aggregate scores.

## Fixed-score comparison

The row identifier Legacy_Stage16_LatentRho in the original tables denotes the latent-correlation plug-in approximation. It uses the single-area variance approximation of Hanley and McNeil (1982) at the average observed AUROC and substitutes the simulation score correlation for the correlation between estimated ROC areas. The original paired procedure (1983) transforms correlations. See simulations/inference_methods.py for the implementation.

## Decision thresholds

For the challenger with the highest mean AUROC, g denotes its mean advantage over the baseline, s the paired DeLong SE on the first draw and w the fraction of draws in which it beat the baseline. Rule C adopted the challenger if g − 2.394s > 0.01, using a one-sided Bonferroni critical value for six contrasts. Rule D adopted under the same condition or when g ≥ 0.05, g − 1.96s > 0 and w ≥ 0.8. Otherwise it retained the challenger for validation if g ≥ 0.005 and either w ≥ 0.8 or g ≥ 0.020. Of the remaining cases, it withheld ranking when |g| < 0.015 and either at least three models won across draws or w < 0.6. In all other cases it preferred the baseline.
