"""Session 4 adapted: Binary Logit, odds ratios, AMEs, LR and ROC.
Run: python login.py /path/to/ZA7885_v1-0-0.dta
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from sklearn.calibration import calibration_curve
from data_preparation import load_sample, input_path, OUT, FORMULA, evaluate


def main():
    # -- Load and shape --------------------------------------------
    d = load_sample(input_path())
    print(pd.crosstab(d["no_info"], d["esg_gap"]))
    print(d["esg_gap"].value_counts(normalize=True))

    # -- Fit -------------------------------------------------------
    # Same smf.logit as the cheatsheet. Country clustering is retained.
    full = smf.logit(FORMULA, data=d).fit(
        disp=False, cov_type="cluster", use_t=True,
        cov_kwds={"groups": d["isocntry"], "use_correction": True})
    reduced = smf.logit(FORMULA.replace(" + low_conf", ""), data=d).fit(
        disp=False, cov_type="cluster", use_t=True,
        cov_kwds={"groups": d["isocntry"], "use_correction": True})

    # -- Read the fit ----------------------------------------------
    print(full.summary())
    print("Outcome counts by confidence:")
    print(pd.crosstab(d["low_conf"], d["esg_gap"]))
    print("Converged:", full.mle_retvals["converged"])
    if not full.mle_retvals["converged"]:
        raise RuntimeError("Logit did not converge; inspect the data and specification.")
    coef = pd.DataFrame({"coefficient": full.params, "cluster_SE": full.bse,
                         "p_value": full.pvalues, "odds_ratio": np.exp(full.params),
                         "OR_CI_low": np.exp(full.conf_int()[0]),
                         "OR_CI_high": np.exp(full.conf_int()[1])})
    coef.to_csv(OUT / "logit_coefficients.csv")

    # dummy=True gives discrete 0->1 changes for binary predictors.
    # Only the two binary predictors and continuous age are reported here.
    effects = full.get_margeff(at="overall", dummy=True)
    ame = effects.summary_frame().loc[["no_info", "low_conf", "d1"]].copy()
    # get_margeff uses normal-reference intervals by default. Keep the paper's
    # t(G-1) reference explicitly, using the clustered marginal-effect SEs.
    df = d["isocntry"].nunique() - 1
    critical = stats.t.ppf(0.975, df)
    result = pd.DataFrame({"AME": ame["dy/dx"], "cluster_SE": ame["Std. Err."]})
    result["CI_low"] = result["AME"] - critical * result["cluster_SE"]
    result["CI_high"] = result["AME"] + critical * result["cluster_SE"]
    result["p_value"] = 2 * stats.t.sf(
        abs(result["AME"] / result["cluster_SE"]), df)
    result.to_csv(OUT / "logit_ame.csv")
    print("Average marginal effects (probability units):\n", result)

    # -- Choose and validate ---------------------------------------
    lr = 2 * (full.llf - reduced.llf)
    lr_p = stats.chi2.sf(lr, df=1)
    # Conventional LR is not a country-cluster-robust significance test.
    print(f"Conventional LR = {lr:.4f}, df=1, p={lr_p:.6g}")
    print(f"McFadden pseudo-R2 = {full.prsquared:.4f}")
    fit_table = pd.DataFrame([
        {"model": name, "log_likelihood": fit.llf, "AIC": fit.aic,
         "BIC": fit.bic, "parameters": len(fit.params),
         "McFadden_R2": fit.prsquared,
         "AUC": evaluate(d["esg_gap"], fit.predict(d))["AUC"]}
        for name, fit in [("without confidence", reduced), ("with confidence", full)]])
    fit_table.to_csv(OUT / "logit_fit_comparison.csv", index=False)
    p = full.predict(d)  # probabilities, not classes
    diagnostics = {"n": len(d), "parameters": len(full.params),
                   "countries": d["isocntry"].nunique(),
                   "converged": bool(full.mle_retvals["converged"]),
                   "max_abs_coefficient": float(abs(full.params).max()),
                   "LR_add_confidence": float(lr), "LR_df": 1,
                   "LR_p_conventional": float(lr_p),
                   **evaluate(d["esg_gap"], p)}
    (OUT / "logit_diagnostics.json").write_text(
        json.dumps(diagnostics, indent=2, default=float))
    print("Full-sample diagnostics:", diagnostics)

    # -- Plot ------------------------------------------------------
    # Full-sample curves are descriptive; held-out comparison is in Session 8.
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    fpr, tpr, _ = roc_curve(d["esg_gap"], p)
    axes[0].plot(fpr, tpr)
    axes[0].plot([0, 1], [0, 1], "--", color="grey")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate")
    observed, predicted = calibration_curve(d["esg_gap"], p, n_bins=10, strategy="quantile")
    axes[1].plot(predicted, observed, "o-")
    axes[1].plot([0, 1], [0, 1], "--", color="grey")
    axes[1].set(xlabel="Mean predicted gap probability", ylabel="Observed gap share")
    fig.tight_layout()
    fig.savefig(OUT / "logit_roc_calibration.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

