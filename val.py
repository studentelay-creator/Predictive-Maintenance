import os
import pickle
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

# Ensure plots directory exists
os.makedirs("plots", exist_ok=True)

def evaluate_model(model, X_test, y_test, label):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba)
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    return {
        "model": label,
        "roc_auc": roc,
        "confusion_matrix": cm,
        "classification_report": report,
        "fpr": fpr,
        "tpr": tpr,
        "y_pred": y_pred,
        "y_proba": y_proba
    }

def plot_roc_curves(results, save_path="plots/roc_curves.png"):
    plt.figure(figsize=(6, 5))
    for result in results:
        plt.plot(result["fpr"], result["tpr"], label=f"{result['model']} (AUC = {result['roc_auc']:.2f})")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_confusion_matrix(cm, model_name, save_path=None):
    if save_path is None:
        save_path = f"plots/{model_name}_confusion_matrix.png"
    plt.figure(figsize=(4, 3))
    plt.imshow(cm, interpolation='nearest', cmap='viridis')
    plt.title(f"{model_name} Confusion Matrix")
    plt.colorbar()
    tick_marks = range(cm.shape[0])
    plt.xticks(tick_marks, tick_marks)
    plt.yticks(tick_marks, tick_marks)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_class_distribution(y_test, save_path="plots/class_distribution.png"):
    plt.figure(figsize=(4, 3))
    pd.Series(y_test).value_counts().plot(kind="bar")
    plt.title("Class Distribution in Test Set")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def compare_models(X_test, y_test):
    with open("artifacts/rf_model.pkl", "rb") as f:
        rf_model = pickle.load(f)
    with open("artifacts/xgb_model.pkl", "rb") as f:
        xgb_model = pickle.load(f)

    rf_results = evaluate_model(rf_model, X_test, y_test, "Random Forest")
    xgb_results = evaluate_model(xgb_model, X_test, y_test, "XGBoost")

    with open("report_summary.txt", "w") as f:
        for result in [rf_results, xgb_results]:
            f.write(f"Model: {result['model']}\n")
            f.write(f"ROC AUC Score: {result['roc_auc']:.4f}\n")
            f.write("Confusion Matrix:\n")
            f.write(str(result["confusion_matrix"]) + "\n")
            f.write("Classification Report:\n")
            for label, metrics in result["classification_report"].items():
                f.write(f"{label}: {metrics}\n")
            f.write("\n" + "-"*50 + "\n\n")

    # Print and plot metrics
    for result in [rf_results, xgb_results]:
        print(f"Model: {result['model']}")
        report = result["classification_report"]
        print(f"Accuracy: {report['accuracy']:.4f}")
        print(f"Precision: {report['1']['precision']:.4f}")
        print(f"Recall: {report['1']['recall']:.4f}")
        print(f"F1-score: {report['1']['f1-score']:.4f}")
        print("Confusion Matrix:")
        print(result["confusion_matrix"])
        print(f"ROC AUC Score: {result['roc_auc']:.4f}")
        print("-" * 50)

        # Save confusion matrix plot
        plot_confusion_matrix(result["confusion_matrix"], result["model"])

    # Save ROC curve and class distribution plots
    plot_roc_curves([rf_results, xgb_results])
    plot_class_distribution(y_test)

    return rf_results, xgb_results

if __name__ == "__main__":
    # Example: Load X_test and y_test if you have them saved as pickles
    with open("artifacts/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("artifacts/feature_columns.pkl", "rb") as f:
        feature_columns = pickle.load(f)
    with open("artifacts/X_test.pkl", "rb") as f:
        X_test = pickle.load(f)
    with open("artifacts/y_test.pkl", "rb") as f:
        y_test = pickle.load(f)

compare_models(X_test, y_test)