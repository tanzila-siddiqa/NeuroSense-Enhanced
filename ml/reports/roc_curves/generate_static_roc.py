
import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

# Project-root-relative paths
models = {
    "Spiral (ConvNeXt-Tiny)": (
        "ml/reports/image_model_evaluation/spiral/"
        "spiral_convnext_tiny_test_predictions.csv"
    ),
    "Circle (MobileNetV2)": (
        "ml/reports/image_model_evaluation/circle/"
        "circle_mobilenet_v2_test_predictions.csv"
    ),
    "Meander (VGG16)": (
        "ml/reports/image_model_evaluation/meander/"
        "meander_vgg16_test_predictions.csv"
    ),
}

output_dir = "ml/reports/roc_curves"
os.makedirs(output_dir, exist_ok=True)

plt.figure(figsize=(7, 6))

for model_name, csv_path in models.items():
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Missing prediction file: {csv_path}")

    df = pd.read_csv(csv_path)

    required_columns = {"actual_label", "pd_probability"}
    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"{csv_path} must contain {required_columns}. "
            f"Found: {list(df.columns)}"
        )

    # HC = 0, PD = 1
    y_true = df["actual_label"].map({"HC": 0, "PD": 1})

    if y_true.isna().any():
        raise ValueError(f"Unexpected labels in {csv_path}")

    y_score = pd.to_numeric(df["pd_probability"], errors="raise")

    if y_score.isna().any() or not y_score.between(0, 1).all():
        raise ValueError(f"Invalid PD probabilities in {csv_path}")

    fpr, tpr, _ = roc_curve(y_true, y_score)
    auc_value = roc_auc_score(y_true, y_score)

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{model_name} (AUC = {auc_value:.4f})"
    )

    print(
        f"{model_name}: "
        f"samples={len(df)}, "
        f"AUC={auc_value:.4f}"
    )

# Chance-level reference
plt.plot(
    [0, 1], [0, 1],
    linestyle="--",
    linewidth=1,
    label="Chance level"
)

plt.xlabel("False Positive Rate (1 - Specificity)")
plt.ylabel("True Positive Rate (Sensitivity)")
plt.title("ROC Curves for Static Drawing Models")
plt.xlim(0, 1)
plt.ylim(0, 1.05)
plt.grid(alpha=0.25)
plt.legend(loc="lower right", fontsize=9)
plt.tight_layout()

png_path = os.path.join(output_dir, "static_drawing_roc.png")
pdf_path = os.path.join(output_dir, "static_drawing_roc.pdf")

plt.savefig(png_path, dpi=300, bbox_inches="tight")
plt.savefig(pdf_path, bbox_inches="tight")
plt.close()

print("\nStatic ROC graph generated successfully.")
print(f"PNG: {png_path}")
print(f"PDF: {pdf_path}")
