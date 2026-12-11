from pathlib import Path
import pandas as pd

def save_run_summary(
    raw_rows: int,
    cleaned_rows: int,
    sales_rows: int,
    customer_rows: int,
    best_k: int,
    kmeans_metrics: pd.DataFrame,
    rules: pd.DataFrame,
    output_dir: str
):
    """Save a concise record of pipeline outputs; does not imply predictive accuracy."""
    summary = pd.DataFrame([
        ("Input transaction rows", raw_rows),
        ("Rows after cleaning", cleaned_rows),
        ("Valid positive sales rows", sales_rows),
        ("Sales rows with CustomerID", customer_rows),
        ("Selected K-Means cluster count", best_k),
        ("Association rules discovered", len(rules))
    ], columns=["Measure", "Value"])

    out = Path(output_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "tables/pipeline_summary.csv", index=False)
    kmeans_metrics.to_csv(out / "tables/kmeans_evaluation.csv", index=False)
    return summary
