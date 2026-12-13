"""FL509: load, recode and describe the sample used in the paper.

The bundled CSV is used by default. A CSV or Stata path can also be passed
on the command line. Generated results are written to outputs/.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_score, recall_score, roc_auc_score,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
FORMULA = "esg_gap ~ no_info + low_conf + d1 + C(education) + C(isocntry)"
FEATURES = ["low_conf", "no_info", "d1", "education", "isocntry"]


def input_path():
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    csv = HERE / "ZA7885_v1-0-0.csv"
    return csv if csv.exists() else HERE / "ZA7885_v1-0-0.dta"


def read_source(path):
    # -- Load and shape --------------------------------------------
    if not Path(path).is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if Path(path).suffix.lower() == ".csv":
        raw = pd.read_csv(path, dtype={"isocntry": str})
    elif Path(path).suffix.lower() == ".dta":
        raw = pd.read_stata(path, convert_categoricals=False)
    else:
        raise ValueError("Use a CSV (.csv) or Stata (.dta) file.")
    return raw


def recode(raw):
    d = raw.copy()
    d["att"] = d["q10_3"].isin([1, 2]) | d["q10_4"].isin([1, 2])
    # Q10: 1/2 agree; 3/4 disagree; 997 not applicable; 998 don't know.
    d["esg_gap"] = d["q10_1"].map({1: 0, 2: 0, 3: 1, 4: 1})
    d["no_info"] = d["q10_2"].map({1: 0, 2: 0, 3: 1, 4: 1})
    # DX2: 1/2 confident, 3/4 not confident; this is not an agreement scale.
    d["low_conf"] = d["dx2"].map({1: 0, 2: 0, 3: 1, 4: 1})
    # Education codes 996 (studying) and 997 (never in education) are valid.
    d["education"] = d["d4r2"].where(d["d4r2"].isin([1, 2, 3, 996, 997]))
    return d


def load_sample(path):
    d = recode(read_source(path))
    d = d.loc[d["att"] & d["d1"].between(15, 100)].copy()
    d = d.dropna(subset=["esg_gap", "no_info", "low_conf", "d1",
                         "education", "isocntry"])
    d["esg_gap"] = d["esg_gap"].astype(int)
    d["education"] = d["education"].astype(int).astype(str)
    d["isocntry"] = d["isocntry"].astype(str)
    # Preserve source order: the paper's split was constructed in this order.
    d = d.reset_index(drop=True)
    OUT.mkdir(exist_ok=True)
    return d


def split_sample(d):
    """Same country-by-outcome 80/20 split as the paper; not a time series."""
    rng = np.random.default_rng(20261207)
    test_rows = []
    for _, group in d.groupby(["isocntry", "esg_gap"]):
        rows = group.index.to_numpy().copy()
        rng.shuffle(rows)
        n_test = max(1, int(round(0.20 * len(rows))))
        test_rows.extend(rows[:n_test])
    test = d.loc[sorted(test_rows)].copy()
    train = d.drop(index=test_rows).copy()
    return train, test


def evaluate(y, p):
    """Common metrics and a common 0.50 threshold for all three methods."""
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "AUC": roc_auc_score(y, p),
        # Mean squared probability error also works if an LPM leaves [0,1].
        "Brier_MSE": np.mean((y - p) ** 2),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        "outside_0_1": int(((p < 0) | (p > 1)).sum()),
    }


def describe_sample(path):
    """Export the descriptive tables and missingness used in the paper."""
    raw = read_source(path)
    all_rows = recode(raw)
    d = load_sample(path)
    interested = all_rows.loc[all_rows["att"]].copy()
    retained = interested["uniqid"].isin(d["uniqid"])
    # Sequential exclusions: special survey codes are not numerical scores.
    mask = pd.Series(True, index=all_rows.index)
    steps = [("Supplied archive file", mask.copy()),
             ("Favourable attitude on either item", all_rows["att"]),
             ("Valid awareness outcome", all_rows["esg_gap"].notna()),
             ("Valid information", all_rows["no_info"].notna()),
             ("Valid confidence", all_rows["low_conf"].notna()),
             ("Valid age", all_rows["d1"].between(15, 100)),
             ("Valid education and country", all_rows["education"].notna()
              & all_rows["isocntry"].notna())]
    flow = []
    for label, condition in steps:
        before = int(mask.sum())
        mask &= condition
        flow.append({"step": label, "remaining": int(mask.sum()),
                     "excluded_at_step": before - int(mask.sum())})
    pd.DataFrame(flow).to_csv(OUT / "sample_flow.csv", index=False)
    all_rows.assign(included_model=mask.astype(int))[["uniqid", "isocntry", "att",
        "esg_gap", "no_info", "low_conf", "d1", "education", "w1",
        "included_model"]].to_csv(OUT / "constructed_variables.csv", index=False)
    descriptives = []
    for variable in ["esg_gap", "low_conf", "no_info", "d1"]:
        x = d[variable]
        descriptives.append({"variable": variable, "n": len(x), "mean": x.mean(),
                             "sd": x.std(), "median": x.median(), "min": x.min(),
                             "max": x.max(), "skewness": x.skew(),
                             "mean_w1": np.average(x, weights=d["w1"])})
    pd.DataFrame(descriptives).to_csv(OUT / "descriptives.csv", index=False)
    d["education"].value_counts().sort_index().rename_axis("education").to_csv(
        OUT / "education_counts.csv")
    # Country percentages use the larger attitude-and-valid-outcome sample,
    # exactly as Appendix A; regression N and retention are shown separately.
    country_rows = []
    for country, g in interested.groupby("isocntry"):
        complete_n = int((d["isocntry"] == country).sum())
        known = g.loc[g["esg_gap"].notna() & g["w1"].gt(0)]
        country_rows.append({"country": country, "interested_n": len(g),
            "complete_n": complete_n, "retention_pct": 100 * complete_n / len(g),
            "awareness_valid_n": len(known), "gap_pct_w1":
                100 * np.average(known["esg_gap"], weights=known["w1"])})
    pd.DataFrame(country_rows).to_csv(OUT / "country_descriptives.csv", index=False)
    selection = []
    for label, g in [("retained", interested.loc[retained]),
                     ("excluded", interested.loc[~retained])]:
        for variable in ["d1", "low_conf", "no_info"]:
            selection.append({"group": label, "variable": variable,
                              "valid_n": int(g[variable].notna().sum()),
                              "mean": g[variable].mean()})
    pd.DataFrame(selection).to_csv(OUT / "selection_descriptives.csv", index=False)
    print(f"Complete sample: {len(d):,}; countries: {d.isocntry.nunique()}")
    print(pd.DataFrame(flow).to_string(index=False))
    print(pd.DataFrame(descriptives).to_string(index=False))
    print(pd.crosstab(d["low_conf"], d["esg_gap"]))
    print(d["esg_gap"].value_counts(normalize=True))


if __name__ == "__main__":
    describe_sample(input_path())
