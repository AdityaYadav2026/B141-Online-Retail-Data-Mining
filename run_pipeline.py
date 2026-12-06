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



    

if __name__ == "__main__":
    main()
