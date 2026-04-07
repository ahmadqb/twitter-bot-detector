# src/visualization/plot.py

import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    auc
)

sns.set_style("whitegrid")



def plot_confusion_matrix(y_true, y_pred, save_path=None):

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")

    plt.close()



def plot_roc_curve(y_true, y_proba, save_path=None):

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")

    plt.close()



def plot_precision_recall(y_true, y_proba, save_path=None):

    precision, recall, _ = precision_recall_curve(y_true, y_proba)

    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision)

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")

    plt.close()



def plot_feature_importance(model, feature_names, top_n=20, save_path=None):

    if not hasattr(model, "feature_importances_"):
        print("Model does not support feature importance.")
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[-top_n:]

    plt.figure(figsize=(8, 6))
    plt.barh(range(len(indices)), importances[indices])
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    plt.title("Top Feature Importances")

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")

    plt.close()



def plot_model_comparison(metrics_dict, save_path=None):
    

    models = list(metrics_dict.keys())
    scores = list(metrics_dict.values())

    plt.figure(figsize=(6, 5))
    sns.barplot(x=models, y=scores)

    plt.ylabel("Accuracy")
    plt.title("Model Comparison")

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")

    plt.close()
