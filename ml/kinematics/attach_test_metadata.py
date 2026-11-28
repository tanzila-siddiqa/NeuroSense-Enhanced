from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

METADATA_PATH = (
    BASE_DIR / "three_task_sequences"
    / "three_task_metadata.csv"
)

REPORT_DIR = (
    BASE_DIR / "reports"
    / "three_task_deep_comparison"
)

TASKS = ["spiral", "circle", "meander"]

LABEL_MAPPING = {
    "HC": 0,
    "CONTROL": 0,
    "HEALTHY": 0,
    "PD": 1,
    "PARKINSON": 1,
    "PARKINSON'S": 1,
    "PARKINSONS": 1,
    "PATIENT": 1,
}

metadata = pd.read_csv(METADATA_PATH)

metadata["task"] = (
    metadata["task"].astype(str).str.strip().str.lower()
)

metadata["split"] = (
    metadata["split"].astype(str).str.strip().str.lower()
)

metadata["label_binary"] = (
    metadata["label"]
    .astype(str)
    .str.strip()
    .str.upper()
    .map(LABEL_MAPPING)
)

if metadata["label_binary"].isnull().any():
    raise ValueError("Unknown labels found in metadata.")

for task in TASKS:

    print(f"\nChecking {task.upper()}...")

    task_metadata = (
        metadata[metadata["task"] == task]
        .reset_index(drop=True)
    )

    test_metadata = (
        task_metadata[
            task_metadata["split"].isin(["test"])
        ]
        .reset_index(drop=True)
    )

    prediction_path = (
        REPORT_DIR
        / f"{task}_selected_model_test_predictions.csv"
    )

    predictions = pd.read_csv(prediction_path)

    if len(test_metadata) != len(predictions):
        raise ValueError(
            f"{task}: sample count mismatch."
        )

    expected_labels = (
        test_metadata["label_binary"].to_numpy(dtype=int)
    )

    saved_labels = (
        predictions["true_label"].to_numpy(dtype=int)
    )

    if not (expected_labels == saved_labels).all():
        raise ValueError(
            f"{task}: label ordering mismatch. "
            "No enriched file was saved."
        )

    enriched = predictions.copy()

    enriched.insert(
        0, "participant_id",
        test_metadata["participant_id"].to_numpy()
    )

    enriched.insert(
        1, "source_file",
        test_metadata["source_file"].to_numpy()
    )

    enriched.insert(
        2, "data_origin",
        test_metadata["data_origin"].to_numpy()
    )

    enriched.insert(
        3, "task",
        task
    )

    output_path = (
        REPORT_DIR
        / f"{task}_test_predictions_with_metadata.csv"
    )

    enriched.to_csv(output_path, index=False)

    print(f"[PASS] {task.upper()}: labels and ordering verified.")
    print(f"Saved: {output_path}")

print("\nAll three tasks verified successfully.")