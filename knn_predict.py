"""Session 8, File 2: load the saved KNN and predict a new example.
Run knn_train.py first. Edit the example values below as needed.
"""
import joblib
import pandas as pd
from data_preparation import OUT, FEATURES


def main():
    path = OUT / "knn_final.joblib"
    if not path.exists():
        raise FileNotFoundError("Run knn_train.py before prediction.")
    model = joblib.load(path)
    # Fictional example, not a new survey observation or an estimated result.
    new_person = pd.DataFrame([{
        "low_conf": 0, "no_info": 1, "d1": 45,
        "education": "3", "isocntry": "AT",
    }])[FEATURES]
    print("Model classes:", model.classes_)
    print("Probabilities:", model.predict_proba(new_person))
    print("Predicted class (1 = reported awareness gap):", model.predict(new_person))


if __name__ == "__main__":
    main()

