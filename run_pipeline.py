from pathlib import Path
import argparse
from src.data_loading import load_retail_data
from src.preprocessing import prepare_data
from src.exploratory_analysis import run_eda
from src.customer_segmentation import build_rfm
from src.association_mining import mine_associations
from src.evaluation import save_run_summary

def main():
    parser = argparse.ArgumentParser(description="B141 Online Retail data mining pipeline")
    parser.add_argument(
        "--data",
        default="dataset/OnlineRetail.csv",
        help="Path to the OnlineRetail CSV file"
    )
    parser.add_argument(
        "--output",
        default="outputs",
        help="Directory for generated tables and figures"
    )
    parser.add_argument(
        "--support",
        type=float,
        default=0.01,
        help="Minimum support for Apriori (default: 0.01)"
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=80,
        help="Number of most frequent products used for basket mining"
    )
    args = parser.parse_args()

    output = Path(args.output)
    (output / "figures").mkdir(parents=True, exist_ok=True)
    (output / "tables").mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading dataset...")
    raw = load_retail_data(args.data)
    print(f"Loaded {len(raw):,} rows and {len(raw.columns)} columns.")

    print("[2/6] Cleaning and preparing data...")
    prepared = prepare_data(raw, str(output))
    print(prepared["quality"].to_string(index=False))

    print("[3/6] Exploratory data analysis...")
    run_eda(prepared["sales"], str(output))
    print("EDA tables and figures saved.")

    print("[4/6] RFM and K-Means customer segmentation...")
    rfm, metrics, profiles, best_k = build_rfm(
        prepared["customer_sales"], str(output)
    )
    print(f"Selected k={best_k} based on the highest tested silhouette score.")
    print(profiles.to_string(index=False))

    print("[5/6] Apriori association mining...")
    basket, itemsets, rules = mine_associations(
        prepared["sales"],
        str(output),
        country="United Kingdom",
        min_support=args.support,
        max_items=args.max_items
    )
    print(f"Frequent itemsets: {len(itemsets):,}; association rules: {len(rules):,}")

    print("[6/6] Saving pipeline summary...")
    summary = save_run_summary(
        raw_rows=len(raw),
        cleaned_rows=len(prepared["audit"]),
        sales_rows=len(prepared["sales"]),
        customer_rows=len(prepared["customer_sales"]),
        best_k=best_k,
        kmeans_metrics=metrics,
        rules=rules,
        output_dir=str(output)
    )
    print(summary.to_string(index=False))
    print(f"\nCompleted. Results are in: {output.resolve()}")

if __name__ == "__main__":
    main()
