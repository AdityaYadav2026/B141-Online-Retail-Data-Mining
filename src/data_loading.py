from pathlib import Path
import pandas as pd

EXPECTED_COLUMNS = [
    "InvoiceNo", "StockCode", "Description", "Quantity",
    "InvoiceDate", "UnitPrice", "CustomerID", "Country"
]



def load_retail_data(file_path: str | Path) -> pd.DataFrame:
    """Load the original Online Retail CSV and validate its required columns."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Put OnlineRetail.csv inside the dataset folder."
        )


    # The source file commonly uses Latin-1 encoding.
    try:
        df = pd.read_csv(path, encoding="ISO-8859-1")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="utf-8")

    missing = sorted(set(EXPECTED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    return df
