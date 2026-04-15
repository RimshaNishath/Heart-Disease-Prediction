"""
Heart Disease Prediction - Interactive CLI
------------------------------------------
Trains a model on synthetic data, then asks the user
for their health info and predicts heart disease risk.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from src.generate_data import save_dataset
from src.preprocess import load_data, clean_data, prepare_features
from src.model import get_models, train_and_evaluate
from src.visualize import (
    plot_target_distribution,
    plot_correlation_heatmap,
    plot_confusion_matrices,
    plot_model_comparison,
    plot_feature_importance,
)

DATA_PATH = "data/heart.csv"


def ask_user_input() -> np.ndarray:
    """Prompt user for health details and return as feature array."""
    print("\n" + "="*50)
    print("   HEART DISEASE PREDICTION SYSTEM")
    print("="*50)
    print("Please answer the following questions:\n")

    def get_int(prompt, min_val, max_val):
        while True:
            try:
                val = int(input(prompt))
                if min_val <= val <= max_val:
                    return val
                print(f"  Please enter a value between {min_val} and {max_val}.")
            except ValueError:
                print("  Invalid input. Please enter a number.")

    def get_float(prompt, min_val, max_val):
        while True:
            try:
                val = float(input(prompt))
                if min_val <= val <= max_val:
                    return val
                print(f"  Please enter a value between {min_val} and {max_val}.")
            except ValueError:
                print("  Invalid input. Please enter a number.")

    age       = get_int("Age (29-77): ", 29, 77)
    sex       = get_int("Sex (0 = Female, 1 = Male): ", 0, 1)
    cp        = get_int("Chest Pain Type (0=typical angina, 1=atypical, 2=non-anginal, 3=asymptomatic): ", 0, 3)
    trestbps  = get_int("Resting Blood Pressure in mm Hg (94-200): ", 94, 200)
    chol      = get_int("Serum Cholesterol in mg/dl (126-564): ", 126, 564)
    fbs       = get_int("Fasting Blood Sugar > 120 mg/dl? (0 = No, 1 = Yes): ", 0, 1)
    restecg   = get_int("Resting ECG Results (0=normal, 1=ST-T abnormality, 2=left ventricular hypertrophy): ", 0, 2)
    thalach   = get_int("Maximum Heart Rate Achieved (71-202): ", 71, 202)
    exang     = get_int("Exercise Induced Angina (0 = No, 1 = Yes): ", 0, 1)
    oldpeak   = get_float("ST Depression Induced by Exercise (0.0-6.2): ", 0.0, 6.2)
    slope     = get_int("Slope of Peak Exercise ST Segment (0=upsloping, 1=flat, 2=downsloping): ", 0, 2)
    ca        = get_int("Number of Major Vessels Colored by Fluoroscopy (0-3): ", 0, 3)
    thal      = get_int("Thalassemia (1=normal, 2=fixed defect, 3=reversible defect): ", 1, 3)

    return np.array([[age, sex, cp, trestbps, chol, fbs, restecg,
                      thalach, exang, oldpeak, slope, ca, thal]])


def predict_for_user(model, scaler, user_data: np.ndarray):
    """Scale input and predict."""
    user_scaled = scaler.transform(user_data)
    prediction = model.predict(user_scaled)[0]
    probability = model.predict_proba(user_scaled)[0][1] * 100

    print("\n" + "="*50)
    print("           PREDICTION RESULT")
    print("="*50)

    if prediction == 1:
        print(f"  Result : HEART DISEASE DETECTED")
        print(f"  Risk   : {probability:.1f}%")
        print("\n  Please consult a doctor for a proper diagnosis.")
    else:
        print(f"  Result : NO HEART DISEASE DETECTED")
        print(f"  Risk   : {probability:.1f}%")
        print("\n  Keep maintaining a healthy lifestyle!")

    print("="*50)
    print("  NOTE: This is an ML-based prediction only,")
    print("  not a medical diagnosis.")
    print("="*50 + "\n")


def main():
    # --- Generate dataset if not present ---
    if not os.path.exists(DATA_PATH):
        print("Generating training data...")
        save_dataset(DATA_PATH)

    # --- Load, clean, prepare ---
    df = load_data(DATA_PATH)
    df = clean_data(df)
    X_train, X_test, y_train, y_test, scaler = prepare_features(df)

    # --- Train models ---
    print("\nTraining models, please wait...")
    models = get_models()
    results = train_and_evaluate(models, X_train, X_test, y_train, y_test)

    # --- Graphs: data exploration ---
    print("\nGenerating graphs...")
    plot_target_distribution(df)
    plot_correlation_heatmap(df)

    # --- Graphs: model results ---
    plot_confusion_matrices(results, y_test)
    plot_model_comparison(results)

    # --- Feature importance from Random Forest ---
    rf_model = results["Random Forest"]["model"]
    feature_names = df.drop(columns=["target"]).columns.tolist()
    plot_feature_importance(rf_model, feature_names)

    # --- Pick best model ---
    best_name = max(results, key=lambda k: results[k]["accuracy"])
    best_model = results[best_name]["model"]
    print(f"\nUsing best model: {best_name} (Accuracy: {results[best_name]['accuracy']:.2%})")

    # --- Interactive prediction loop ---
    while True:
        user_data = ask_user_input()
        predict_for_user(best_model, scaler, user_data)

        again = input("Check another patient? (yes/no): ").strip().lower()
        if again not in ("yes", "y"):
            print("\nThank you for using the Heart Disease Prediction System.")
            break


if __name__ == "__main__":
    main()
