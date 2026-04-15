import numpy as np
import pandas as pd
import os


def generate_heart_dataset(n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic heart disease dataset mimicking the UCI Cleveland dataset.
    Features: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang,
              oldpeak, slope, ca, thal, target
    """
    rng = np.random.RandomState(random_state)

    age = rng.randint(29, 77, n_samples)
    sex = rng.randint(0, 2, n_samples)                          # 0=female, 1=male
    cp = rng.randint(0, 4, n_samples)                           # chest pain type
    trestbps = rng.randint(94, 200, n_samples)                  # resting blood pressure
    chol = rng.randint(126, 564, n_samples)                     # serum cholesterol
    fbs = (rng.rand(n_samples) > 0.85).astype(int)             # fasting blood sugar > 120
    restecg = rng.randint(0, 3, n_samples)                      # resting ECG results
    thalach = rng.randint(71, 202, n_samples)                   # max heart rate achieved
    exang = (rng.rand(n_samples) > 0.67).astype(int)           # exercise induced angina
    oldpeak = np.round(rng.uniform(0, 6.2, n_samples), 1)      # ST depression
    slope = rng.randint(0, 3, n_samples)                        # slope of peak exercise ST
    ca = rng.randint(0, 4, n_samples)                           # number of major vessels
    thal = rng.choice([1, 2, 3], n_samples)                     # thalassemia

    # Build a realistic target based on risk factors
    risk_score = (
        (age > 55).astype(int) * 1.5
        + (sex == 1).astype(int) * 0.8
        + (cp == 0).astype(int) * 1.2
        + (trestbps > 140).astype(int) * 0.7
        + (chol > 240).astype(int) * 0.5
        + (fbs == 1).astype(int) * 0.4
        + (thalach < 140).astype(int) * 1.0
        + (exang == 1).astype(int) * 1.3
        + (oldpeak > 2).astype(int) * 1.1
        + (ca > 0).astype(int) * 1.4
        + rng.normal(0, 0.5, n_samples)   # noise
    )

    target = (risk_score > risk_score.mean()).astype(int)

    df = pd.DataFrame({
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps,
        "chol": chol, "fbs": fbs, "restecg": restecg, "thalach": thalach,
        "exang": exang, "oldpeak": oldpeak, "slope": slope, "ca": ca,
        "thal": thal, "target": target,
    })

    return df


def save_dataset(path: str = "data/heart.csv"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = generate_heart_dataset()
    df.to_csv(path, index=False)
    print(f"Dataset saved to {path}  ({len(df)} rows)")
    return df
