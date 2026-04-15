import matplotlib
matplotlib.use("Agg")  # non-interactive — saves to files without blocking input
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np


def plot_target_distribution(df: pd.DataFrame, target_col: str = "target"):
    plt.figure(figsize=(6, 4))
    sns.countplot(x=target_col, data=df, palette="Set2")
    plt.title("Heart Disease Distribution (0 = No, 1 = Yes)")
    plt.xlabel("Target")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("target_distribution.png")
    plt.close()
    print("  Saved: target_distribution.png")


def plot_correlation_heatmap(df: pd.DataFrame):
    plt.figure(figsize=(12, 8))
    corr = df.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("correlation_heatmap.png")
    plt.close()
    print("  Saved: correlation_heatmap.png")


def plot_confusion_matrices(results: dict, y_test):
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, (name, res) in zip(axes, results.items()):
        sns.heatmap(
            res["confusion_matrix"],
            annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["No Disease", "Disease"],
            yticklabels=["No Disease", "Disease"],
        )
        ax.set_title(f"{name}\nAccuracy: {res['accuracy']:.2%}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig("confusion_matrices.png")
    plt.close()
    print("  Saved: confusion_matrices.png")


def plot_model_comparison(results: dict):
    names = list(results.keys())
    accuracies = [res["accuracy"] for res in results.values()]
    plt.figure(figsize=(8, 5))
    bars = sns.barplot(x=names, y=accuracies, palette="viridis")
    plt.ylim(0, 1)
    plt.title("Model Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.xlabel("Model")
    for bar, acc in zip(bars.patches, accuracies):
        bars.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{acc:.2%}", ha="center", fontsize=11,
        )
    plt.tight_layout()
    plt.savefig("model_comparison.png")
    plt.close()
    print("  Saved: model_comparison.png")


def plot_feature_importance(model, feature_names: list):
    if not hasattr(model, "feature_importances_"):
        print("Model does not support feature importances.")
        return
    importances = pd.Series(model.feature_importances_, index=feature_names)
    importances = importances.sort_values(ascending=False)
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances.values, y=importances.index, palette="magma")
    plt.title("Feature Importances (Random Forest)")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    plt.close()
    print("  Saved: feature_importance.png")
