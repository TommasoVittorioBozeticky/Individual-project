# Individual project — Tommaso Bozeticky

## Files

| File | Purpose |
| --- | --- |
| data_preparation.py | Reads the dataset, constructs the variables and sample, and exports descriptive statistics and missingness. |
| login.py | Main binary Logit: country-clustered standard errors, coefficients, odds ratios, marginal effects and model fit. |
| ols.py | OLS/LPM benchmark: coefficients, clustered uncertainty, VIF and influence diagnostics. |
| knn_train.py | Tunes KNN within training, compares the three models on the same test set, and saves predictions, figures and the trained pipeline. |
| knn_predict.py | Loads the trained KNN and predicts one fictional example. Run training first. |
| run_all.py | Runs all scripts in order and records software versions, seeds and input checksum. |
| ZA7885_v1-0-0.csv | Flash Eurobarometer 509 input, preserving numeric survey codes. |
| requirements.txt | Reference dependency versions for Python 3.12. |
| provenance.json | Dataset source, version, checksum and analytical settings. |

## Run

Create and activate a Python 3.12 virtual environment, then run from the extracted folder:

```bash
python -m pip install -r requirements.txt
python run_all.py
```

Alternatively supply an explicit input path:

```bash
python run_all.py "/absolute/path/to/ZA7885_v1-0-0.csv"
```

Results are generated in `outputs/`; no precomputed results are required. Python and packages must be installed in the selected environment. The virtual environment is not included in this archive.

## Sample and models

Research question: among European consumers interested in sustainable finance, is financial confidence associated with knowing whether their savings and investments are sustainable, after accounting for reported sustainability information?

Interested respondents agree (1/2) with Q10_3 or Q10_4. Gap is Q10_1 disagreement (3/4); no_info is Q10_2 disagreement; low_conf is DX2 codes 3/4. Other responses on these items are excluded. Education codes 1, 2, 3, 996 and 997 are retained as categories. Age is restricted to 15–100; complete cases are retained.

Formula:

```python
esg_gap ~ no_info + low_conf + d1 + C(education) + C(isocntry)
```

Expected complete sample: 12,404 respondents, 27 countries; training/test: 9,920/2,484. Split seed 20261207; five-fold CV seed 20261208. Logit is the principal method, LPM the benchmark and KNN a secondary prediction comparison. Logit/LPM inference uses country clustering with finite-sample correction and a t(26) reference. Models are unweighted conditional sample associations; w1 is used for descriptive statistics. Country controls and clustering do not remove selection bias or support causal claims.

KNN standardises age, passes binary variables through as 0/1 and one-hot encodes education/country inside the CV pipeline. Candidate k values: 5, 15, 25, 35, 51, 75, 101, 125; selection by validation ROC-AUC. All models share the same test rows and 0.50 classification threshold.

## Outputs used in the paper

- Sample and data tables: sample_flow.csv, descriptives.csv, country_descriptives.csv.
- Coefficients: logit_coefficients.csv, lpm_coefficients.csv.
- Marginal effects: logit_ame.csv (multiply by 100 for percentage points).
- Fit comparison: logit_fit_comparison.csv.
- Held-out comparison: test_comparison.csv.
- Paper Figure 1: benchmark_roc.png; Figure 2: test_calibration.png (Logit, LPM and KNN).
- Additional KNN diagnostics: knn_cross_validation.csv, knn_cv_roc.png.
- Trained pipeline: knn_final.joblib; predictions: test_predictions.csv.

Expected principal results: Logit confidence coefficient about 0.4351, AME 0.08169; OLS coefficient about 0.08333 and R² 0.21294; selected KNN k=25. The author-run KNN test AUC is about 0.7480; tiny differences across environments can arise from tied neighbours. No script forces agreement with published numbers. Individual source and generated records should not be interpreted as verified holdings or objective knowledge.

Source: GESIS ZA7885 v1.0.0, https://doi.org/10.4232/1.14202.
