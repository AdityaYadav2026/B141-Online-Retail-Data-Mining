
import pandas as pd


def prepare_data(raw: pd.DataFrame, output_dir: str) -> dict:
    """Clean types and create separate audit, sales, and customer-analysis datasets."""

    df = raw.copy()
    original_rows = len(df)

    # Convert fields to their intended data types.
    df["InvoiceNo"] = df["InvoiceNo"].astype("string").str.strip()
    df["StockCode"] = df["StockCode"].astype("string").str.strip()
    df["Description"] = df["Description"].astype("string").str.strip()
    df["Country"] = df["Country"].astype("string").str.strip()

    df["InvoiceDate"] = pd.to_datetime(
        df["InvoiceDate"],
        format="%m/%d/%Y %H:%M",
        errors="coerce"
    )

    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    df["CustomerID"] = pd.to_numeric(
        df["CustomerID"], errors="coerce"
    ).astype("Int64")

    invalid_date_rows = int(df["InvoiceDate"].isna().sum())

    df = df.dropna(
        subset=[
            "InvoiceNo",
            "StockCode",
            "InvoiceDate",
            "Quantity",
            "UnitPrice"
        ]
    )

    rows_after_required_fields = len(df)

    # Remove exact duplicate records.
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    # Identify cancellation invoices.
    df["IsCancellation"] = (
        df["InvoiceNo"].str.upper().str.startswith("C", na=False)
    )

    df["LineRevenue"] = df["Quantity"] * df["UnitPrice"]

    # --------------------------------------------------
    # Cancellation-aware transaction matching
    # --------------------------------------------------

    # Identify normal positive sales and negative cancellations.
    positive_mask = (
        (~df["IsCancellation"])
        & (df["Quantity"] > 0)
        & (df["UnitPrice"] > 0)
    )

    cancellation_mask = (
        df["IsCancellation"]
        & (df["Quantity"] < 0)
        & (df["UnitPrice"] > 0)
    )

    # Default: no positive sale has been confirmed as reversed.
    df["IsReversedSale"] = False

    # Match only records with a known CustomerID.
    # Calendar date is used because invoice times can differ.
    matchable_positive = (
        positive_mask
        & df["CustomerID"].notna()
        & df["Description"].notna()
    )

    matchable_cancellations = (
        cancellation_mask
        & df["CustomerID"].notna()
        & df["Description"].notna()
    )

    match_columns = [
        "CustomerID",
        "StockCode",
        "Description",
        "UnitPrice",
        "_InvoiceDay",
        "_AbsQuantity"
    ]

    df["_InvoiceDay"] = df["InvoiceDate"].dt.normalize()
    df["_AbsQuantity"] = df["Quantity"].abs()

    positive_matches = df.loc[
        matchable_positive, match_columns
    ].copy()

    positive_matches["_RowIndex"] = positive_matches.index

    cancellation_matches = df.loc[
        matchable_cancellations, match_columns
    ].copy()

    # Number repeated identical transactions separately.
    # This prevents one cancellation from removing multiple sales.
    positive_matches["_Occurrence"] = (
        positive_matches.groupby(
            match_columns, dropna=False
        ).cumcount()
    )

    cancellation_matches["_Occurrence"] = (
        cancellation_matches.groupby(
            match_columns, dropna=False
        ).cumcount()
    )

    # Find matching original sales and cancellation records.
    matched_records = positive_matches.merge(
        cancellation_matches[
            match_columns + ["_Occurrence"]
        ],
        on=match_columns + ["_Occurrence"],
        how="inner"
    )

    # Mark only confirmed matched positive sales as reversed.
    reversed_indices = matched_records["_RowIndex"].tolist()

    if reversed_indices:
        df.loc[reversed_indices, "IsReversedSale"] = True

    # Remove temporary matching columns.
    df.drop(
        columns=["_InvoiceDay", "_AbsQuantity"],
        inplace=True
    )

    # Preserve all cleaned records in the audit dataset.
    audit = df.copy()

    # Keep only positive sales that have not been reversed
    # by a matched cancellation transaction.
    sales = df[
        positive_mask & (~df["IsReversedSale"])
    ].copy()

    # Keep matched reversed transactions in a separate audit file.
    reversed_sales = df[
        df["IsReversedSale"]
    ].copy()

    # Customer analysis requires a known customer identifier.
    customer_sales = sales.dropna(
        subset=["CustomerID"]
    ).copy()

    # --------------------------------------------------
    # Data quality summary
    # --------------------------------------------------

    quality = pd.DataFrame({
        "Measure": [
            "Original rows",
            "Rows with invalid/missing required fields removed",
            "Exact duplicate rows removed",
            "Rows after cleaning",
            "Missing CustomerID after cleaning",
            "Missing Description after cleaning",
            "Cancellation invoice rows",
            "Negative quantity rows",
            "Zero or negative unit-price rows",
            "Positive sales rows before cancellation matching",
            "Matched reversed positive sales rows excluded",
            "Valid positive sales rows after cancellation matching",
            "Valid sales rows with CustomerID"
        ],

        "Value": [
            original_rows,
            original_rows - rows_after_required_fields,
            duplicate_count,
            len(audit),
            int(audit["CustomerID"].isna().sum()),
            int(audit["Description"].isna().sum()),
            int(audit["IsCancellation"].sum()),
            int((audit["Quantity"] < 0).sum()),
            int((audit["UnitPrice"] <= 0).sum()),
            int(positive_mask.sum()),
            len(reversed_sales),
            len(sales),
            len(customer_sales)
        ]
    })

    # --------------------------------------------------
    # Save existing and additional output files
    # --------------------------------------------------

    quality.to_csv(
        f"{output_dir}/tables/data_quality_summary.csv",
        index=False
    )

    audit.to_csv(
        f"{output_dir}/tables/cleaned_audit_data.csv",
        index=False
    )

    sales.to_csv(
        f"{output_dir}/tables/valid_sales_data.csv",
        index=False
    )

    reversed_sales.to_csv(
        f"{output_dir}/tables/reversed_sales_audit.csv",
        index=False
    )

    return {
        "audit": audit,
        "sales": sales,
        "customer_sales": customer_sales,
        "quality": quality,
        "invalid_date_rows": invalid_date_rows
    }
