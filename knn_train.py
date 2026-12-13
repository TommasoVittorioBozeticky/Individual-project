"""Session 8, File 1: tune KNN, compare on the same test, and save.
Run: python knn_train.py /path/to/ZA7885_v1-0-0.dta
"""
import joblib
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import confusion_matrix, classification_report, roc_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data_preparation import (
    load_sample, input_path, split_sample, evaluate, OUT, FEATURES, FORMULA,
)


def main():
    # -- Load and shape --------------------------------------------
    d = load_sample(input_path())
    train, test = split_sample(d)
    X_train, y_train = train[FEATURES], train["esg_gap"]
    X_test, y_test = test[FEATURES], test["esg_gap"]
    print(f"Training n={len(train):,}; test n={len(test):,}")
    # The survey is a single wave: no TimeSeriesSplit.
    strata = train["isocntry"] + "_" + y_train.astype(str)
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=20261208
                                ).split(X_train, strata))

    # -- Fit -------------------------------------------------------
    # Adaptation for mixed predictors: standardise age, leave binary indicators
    # at 0/1, and one-hot encode categories. All preprocessing is inside CV.
    prepare = ColumnTransformer([
        ("age", StandardScaler(), ["d1"]),
        ("category", OneHotEncoder(drop=None, handle_unknown="ignore",
                                   sparse_output=False), ["education", "isocntry"]),
        ("binary", "passthrough", ["low_conf", "no_info"]),
    ], sparse_threshold=0)
    knn = make_pipeline(prepare, KNeighborsClassifier(
        weights="uniform", metric="euclidean", algorithm="brute", n_jobs=1))
    k_values = [5, 15, 25, 35, 51, 75, 101, 125]
    search = GridSearchCV(
        knn, {"kneighborsclassifier__n_neighbors": k_values},
        cv=folds, scoring="roc_auc", n_jobs=1, refit=True)
    search.fit(X_train, y_train)
    print("Best K:", search.best_params_["kneighborsclassifier__n_neighbors"])
    print("Mean CV AUC:", search.best_score_)
    pd.DataFrame(search.cv_results_).to_csv(OUT / "knn_cross_validation.csv", index=False)

    # -- Read the fit ----------------------------------------------
    final_model = search.best_estimator_
    positive_column = list(final_model.classes_).index(1)
    p_knn = final_model.predict_proba(X_test)[:, positive_column]
    y_pred = final_model.predict(X_test)
    print(confusion_matrix(y_test, y_pred, labels=[0, 1]))
    print(classification_report(y_test, y_pred, zero_division=0))

    # -- Choose and validate ---------------------------------------
    # Refit each benchmark on training rows, not on the full sample.
    logit = smf.logit(FORMULA, data=train).fit(disp=False)
    lpm = smf.ols(FORMULA, data=train).fit()
    predictions = {"Logit": logit.predict(test), "LPM": lpm.predict(test), "KNN": p_knn}
    rows = [{"model": name, **evaluate(y_test, p)} for name, p in predictions.items()]
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "test_comparison.csv", index=False)
    print(result.to_string(index=False))
    print("Always predict no gap, test accuracy:", (y_test == 0).mean())
    saved = test[["uniqid", "isocntry", "esg_gap"]].copy()
    for name, p in predictions.items():
        saved["p_" + name.lower()] = np.asarray(p)
    saved.to_csv(OUT / "test_predictions.csv", index=False)

    # Descriptive calibration on the same held-out sample.
    from sklearn.calibration import calibration_curve
    fig_cal, ax = plt.subplots(figsize=(4.2, 3.4))
    for name in ["Logit", "LPM", "KNN"]:
        p = predictions[name]
        observed, predicted = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
        ax.plot(predicted, observed, "o-", label=name)
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set(xlabel="Mean predicted gap probability", ylabel="Observed gap share")
    ax.legend(frameon=False)
    fig_cal.tight_layout()
    fig_cal.savefig(OUT / "test_calibration.png", dpi=180)
    plt.close(fig_cal)

    # Paper Figure 1: ROC curves for all three models on the same test rows.
    fig_benchmark, ax = plt.subplots(figsize=(4.6, 3.5))
    for name in ["Logit", "LPM", "KNN"]:
        fpr, tpr, _ = roc_curve(y_test, predictions[name])
        ax.plot(fpr, tpr, label=name)
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set(xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(frameon=False)
    fig_benchmark.tight_layout()
    fig_benchmark.savefig(OUT / "benchmark_roc.png", dpi=180)
    plt.close(fig_benchmark)

    # -- Plot ------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    axes[0].errorbar(k_values, search.cv_results_["mean_test_score"],
                     yerr=search.cv_results_["std_test_score"], fmt="o-")
    axes[0].set(xlabel="Number of neighbours K", ylabel="Mean validation ROC-AUC")
    for name, p in predictions.items():
        fpr, tpr, _ = roc_curve(y_test, p)
        axes[1].plot(fpr, tpr, label=name)
    axes[1].plot([0, 1], [0, 1], "--", color="grey")
    axes[1].set(xlabel="False positive rate", ylabel="True positive rate")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "knn_cv_roc.png", dpi=180)
    plt.close(fig)
    # Save the evaluated training-fitted pipeline. No tuning/refitting on test.
    joblib.dump(final_model, OUT / "knn_final.joblib")


if __name__ == "__main__":
    main()

