from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)


def get_models() -> dict:
    """Return a dict of models to evaluate."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM": SVC(kernel="rbf", probability=True, random_state=42),
    }


def train_and_evaluate(models: dict, X_train, X_test, y_train, y_test) -> dict:
    """Train each model and return evaluation results."""
    results = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        results[name] = {
            "model": model,
            "accuracy": accuracy_score(y_test, y_pred),
            "report": classification_report(y_test, y_pred),
            "confusion_matrix": confusion_matrix(y_test, y_pred),
            "y_pred": y_pred,
        }

        print(f"\n{'='*40}")
        print(f"Model: {name}")
        print(f"Accuracy: {results[name]['accuracy']:.4f}")
        print(results[name]["report"])

    return results
