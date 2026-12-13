"""Python scripts adapted from the professor's Sessions 3, 4 and 8.

Install packages once:
    python -m pip install -r requirements.txt

Run all scripts:
    python run_all.py /path/to/ZA7885_v1-0-0.csv

Or use the CSV already bundled beside these scripts:
    python run_all.py

The original dataset is bundled as CSV. Generated CSV/PNG/joblib results are written
to outputs/. This set follows the cheatsheet APIs and reproduces the simplified paper.
It contains no bootstrap, weighted regression or repeated country-exclusion models.
No result is fabricated if a required dependency or the input file is missing.
"""
from pathlib import Path
import argparse
import hashlib
import json
import importlib.metadata
import platform
import os
import subprocess
import sys


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    default_data = here / "ZA7885_v1-0-0.csv"
    if not default_data.exists():
        default_data = here / "ZA7885_v1-0-0.dta"
    parser.add_argument("data", nargs="?", default=str(default_data))
    args = parser.parse_args()
    data = Path(args.data).resolve()
    if not data.is_file():
        parser.error(f"Dataset not found: {data}")
    env = os.environ.copy()
    # Reproducible neighbour tie handling and no BLAS thread oversubscription.
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    out = here / "outputs"
    out.mkdir(exist_ok=True)
    packages = ["numpy", "pandas", "scipy", "matplotlib", "statsmodels",
                "scikit-learn", "joblib"]
    environment = {"python": platform.python_version(),
                   "packages": {p: importlib.metadata.version(p) for p in packages},
                   "data_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
                   "split_seed": 20261207, "cv_seed": 20261208}
    (out / "environment.json").write_text(json.dumps(environment, indent=2))
    for name in ["data_preparation.py", "login.py", "ols.py",
                 "knn_train.py", "knn_predict.py"]:
        print(f"Running {name}", flush=True)
        subprocess.run([sys.executable, str(here / name), str(data)],
                       cwd=here, env=env, check=True)


if __name__ == "__main__":
    main()
