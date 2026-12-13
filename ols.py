"""Session 3 adapted: OLS as a linear probability model and diagnostics.
Run: python ols.py /path/to/ZA7885_v1-0-0.dta
"""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data_preparation import load_sample, input_path, OUT, FORMULA


def main():
    d = load_sample(input_path())
    # -- Fit -------------------------------------------------------
    fit = smf.ols(FORMULA, data=d).fit(
        cov_type="cluster", use_t=True,
        cov_kwds={"groups": d["isocntry"], "use_correction": True})
    # The global F test includes country dummies at the clustering level.
    # Do not interpret that global test; report coefficient-level inference.
    print(fit.summary2().tables[1])
    print("R2:", fit.rsquared, "Adjusted R2:", fit.rsquared_adj)
    print("RSE:", np.sqrt(fit.mse_resid))
    print("AIC:", fit.aic, "BIC:", fit.bic)
    # Gaussian OLS AIC is not compared with Bernoulli Logit AIC.
    print("Probability range:", fit.fittedvalues.min(), fit.fittedvalues.max())
    print("Outside [0,1]:", ((fit.fittedvalues < 0) | (fit.fittedvalues > 1)).sum())
    table = pd.DataFrame({"coefficient": fit.params, "cluster_SE": fit.bse,
                          "p_value": fit.pvalues, "CI_low": fit.conf_int()[0],
                          "CI_high": fit.conf_int()[1]})
    table.to_csv(OUT / "lpm_coefficients.csv")
    if (OUT / "logit_ame.csv").exists():
        ame = pd.read_csv(OUT / "logit_ame.csv", index_col=0)
        comparison = ame.join(table.loc[ame.index].add_prefix("LPM_"))
        comparison.to_csv(OUT / "logit_lpm_comparison.csv")
        print(comparison)

    # -- Diagnose --------------------------------------------------
    influence = fit.get_influence()
    leverage = influence.hat_matrix_diag
    cooks_d = influence.cooks_distance[0]
    standardized = influence.resid_studentized_internal
    n, p = len(d), len(fit.params)
    print("Cook > 4/n:", (cooks_d > 4 / n).sum())
    print("Leverage > 2p/n:", (leverage > 2 * p / n).sum())
    print("Sum of leverages:", leverage.sum(), "; parameters:", p)
    pd.DataFrame({"uniqid": d["uniqid"], "leverage": leverage,
                  "cooks_distance": cooks_d, "standardized_residual": standardized
                  }).to_csv(OUT / "lpm_influence.csv", index=False)
    # Sensitivity: keep all observations in the main model.
    highest = np.argsort(cooks_d)[-5:]
    d_sensitivity = d.drop(index=highest)
    sensitivity = smf.ols(FORMULA, data=d_sensitivity).fit(
        cov_type="cluster", use_t=True,
        cov_kwds={"groups": d_sensitivity["isocntry"], "use_correction": True})
    print("Confidence coefficient, main / remove highest five Cook values:",
          fit.params["low_conf"], sensitivity.params["low_conf"])

    # Multicollinearity screen from Session 3. VIF depends on dummy coding.
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    vif = pd.DataFrame({"variable": fit.model.exog_names,
                        "VIF": [variance_inflation_factor(fit.model.exog, j)
                                for j in range(fit.model.exog.shape[1])]})
    vif.to_csv(OUT / "lpm_vif.csv", index=False)
    print(vif.loc[vif["variable"] != "Intercept"].to_string(index=False))
    diagnostics = {"n": len(d), "parameters": len(fit.params),
                   "R2": fit.rsquared, "adjusted_R2": fit.rsquared_adj,
                   "RSE": float(np.sqrt(fit.mse_resid)),
                   "min_prediction": float(fit.fittedvalues.min()),
                   "max_prediction": float(fit.fittedvalues.max()),
                   "outside_0_1": int(((fit.fittedvalues < 0) |
                                         (fit.fittedvalues > 1)).sum()),
                   "cook_above_4_over_n": int((cooks_d > 4 / n).sum()),
                   "leverage_above_2p_over_n": int((leverage > 2 * p / n).sum()),
                   "confidence_beta": float(fit.params["low_conf"]),
                   "confidence_beta_without_top5_cook": float(sensitivity.params["low_conf"])}
    (OUT / "lpm_diagnostics.json").write_text(json.dumps(diagnostics, indent=2))

    # -- Plot ------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(8, 6))
    axes[0, 0].scatter(fit.fittedvalues, fit.resid, s=5, alpha=0.2)
    axes[0, 0].axhline(0, color="black", lw=1)
    axes[0, 0].set(xlabel="Fitted gap probability", ylabel="Residual")
    sm.qqplot(standardized, line="45", ax=axes[0, 1], marker=".")
    axes[0, 1].set_title("Q-Q plot (descriptive for binary outcomes)")
    # A binary LPM cannot have Gaussian or constant-variance residuals.
    # The Q-Q plot is not an acceptance test for this probability benchmark.
    axes[1, 0].scatter(fit.fittedvalues, np.sqrt(abs(standardized)), s=5, alpha=0.2)
    axes[1, 0].set(xlabel="Fitted gap probability", ylabel="Sqrt(abs(std. residual))")
    axes[1, 1].stem(cooks_d, markerfmt=",")
    axes[1, 1].axhline(4 / n, color="red", ls="--")
    axes[1, 1].set(xlabel="Observation", ylabel="Cook's distance")
    fig.tight_layout()
    fig.savefig(OUT / "lpm_diagnostics.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

