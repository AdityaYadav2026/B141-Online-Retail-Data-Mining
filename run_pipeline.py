from pathlib import Path
import argparse
from src.data_loading import load_retail_data


def main():
    parser = argparse.ArgumentParser(description="B141 Online Retail data mining pipeline")
    parser.add_argument(
        "--data",
        default="dataset/OnlineRetail.csv",
        help="Path to the OnlineRetail CSV file"
    )
  
    
  
    args = parser.parse_args()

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

if __name__ == "__main__":
    main()
