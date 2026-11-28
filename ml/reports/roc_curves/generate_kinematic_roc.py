
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

models = {
    "Spiral (1D-CNN)": (
        "ml/kinematics/reports/three_task_deep_comparison/"
        "spiral_selected_model_test_predictions.csv"
    ),
    "Circle (CNN-LSTM)": (
        "ml/kinematics/reports/three_task_deep_comparison/"
        "circle_selected_model_test_predictions.csv"
    ),
    "Meander (1D-CNN)": (
        "ml/kinematics/reports/three_task_deep_comparison/"
        "meander_selected_model_test_predictions.csv"
    ),
}

output_dir = "ml/reports/roc_curves"
os.makedirs(output_dir, exist_ok=True)

plt.figure(figsize=(7, 6))

for model_name, csv_path in models.items():
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Missing file: {csv_path}")

    df = pd.read_csv(csv_path)

    required = {"true_label", "predicted_probability"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"Required columns {required} not found in {csv_path}. "
            f"Found: {list(df.columns)}"
        )

    y_true = pd.to_numeric(df["true_label"], errors="raise")
    y_score = pd.to_numeric(
        df["predicted_probability"], errors="raise"
    )

    if y_true.isna().any() or not set(y_true.unique()).issubset({0, 1}):
        raise ValueError(f"Unexpected labels in {csv_path}")

    if y_score.isna().any() or not y_score.between(0, 1).all():
        raise ValueError(f"Invalid probabilities in {csv_path}")

    if y_true.nunique() != 2:
        raise ValueError(f"Both classes are required in {csv_path}")

    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc_value = roc_auc_score(y_true, y_score)

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{model_name} (AUC = {auc_value:.4f})"
    )

    print(f"{model_name}: samples={len(df)}, AUC={auc_value:.4f}")

plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    linewidth=1,
    label="Chance level"
)

plt.xlabel("False Positive Rate (1 - Specificity)")
plt.ylabel("True Positive Rate (Sensitivity)")
plt.title("ROC Curves for Kinematic Drawing Models")
plt.xlim(0, 1)
plt.ylim(0, 1.05)
plt.grid(alpha=0.25)
plt.legend(loc="lower right", fontsize=9)
plt.tight_layout()

png_path = os.path.join(output_dir, "kinematic_drawing_roc.png")
pdf_path = os.path.join(output_dir, "kinematic_drawing_roc.pdf")

plt.savefig(png_path, dpi=300, bbox_inches="tight")
plt.savefig(pdf_path, bbox_inches="tight")
plt.close()

print("\nKinematic ROC graph generated successfully.")
print(f"PNG: {png_path}")
print(f"PDF: {pdf_path}")
