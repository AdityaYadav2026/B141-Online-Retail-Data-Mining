
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

NON_MERCHANDISE_PATTERN = (
    r"\b(?:postage|dotcom|manual|carriage|bank charges?|discount|"
    r"amazon fee|adjustment|check|fee|samples?)\b"
)


def run_eda(sales: pd.DataFrame, output_dir: str) -> dict:
    """Create EDA tables and corrected revenue, country and merchandise charts."""

    figures = Path(output_dir) / "figures"
    tables = Path(output_dir) / "tables"

    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    data = sales.copy()
    data["InvoiceMonth"] = data["InvoiceDate"].dt.to_period("M").astype(str)

    data[["Quantity", "UnitPrice", "LineRevenue"]].describe().T.to_csv(
        tables / "descriptive_statistics.csv"
    )

    monthly = data.groupby("InvoiceMonth", as_index=False).agg(
        Revenue=("LineRevenue", "sum"),
        UnitsSold=("Quantity", "sum"),
        Invoices=("InvoiceNo", "nunique")
    )

    monthly.to_csv(tables / "monthly_sales_summary.csv", index=False)

    country = data.groupby("Country", as_index=False).agg(
        Revenue=("LineRevenue", "sum"),
        Invoices=("InvoiceNo", "nunique"),
        Customers=("CustomerID", "nunique")
    ).sort_values("Revenue", ascending=False)

    country.to_csv(tables / "country_sales_summary.csv", index=False)

    # Exclude service/fee/administrative descriptions from merchandise rankings.
    merchandise = data[
        data["Description"].notna()
        & ~data["Description"].str.contains(
            NON_MERCHANDISE_PATTERN, case=False, regex=True, na=False
        )
    ].copy()

    merchandise_products = merchandise.groupby(
        ["StockCode", "Description"], as_index=False
    ).agg(
        Revenue=("LineRevenue", "sum"),
        UnitsSold=("Quantity", "sum"),
        Invoices=("InvoiceNo", "nunique")
    ).sort_values("Revenue", ascending=False)

    top_products = merchandise_products.head(15)

    merchandise_products.to_csv(
        tables / "merchandise_product_sales.csv", index=False
    )

    top_products.to_csv(
        tables / "top_15_merchandise_products.csv", index=False
    )

    sns.set_theme(style="whitegrid")

    # 1. Monthly revenue
    plt.figure(figsize=(12, 6))

    sns.lineplot(
        data=monthly,
        x="InvoiceMonth",
        y="Revenue",
        marker="o"
    )

    plt.xticks(rotation=45, ha="right")
    plt.title("Monthly Online Retail Revenue")
    plt.xlabel("Invoice month")
    plt.ylabel("Revenue")
    plt.tight_layout()

    plt.savefig(figures / "monthly_revenue.png", dpi=180)
    plt.close()

    # 2. Top 10 countries including UK (logarithmic scale)
    top_countries = country.head(10).copy()

    plt.figure(figsize=(11, 6))

    ax = plt.gca()
    ax.bar(top_countries["Country"], top_countries["Revenue"])
    ax.set_yscale("log")

    ax.set_title("Top 10 Countries by Revenue (Logarithmic Scale)")
    ax.set_xlabel("Country")
    ax.set_ylabel("Revenue (log scale)")

    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()

    plt.savefig(figures / "top_countries_revenue_log.png", dpi=180)
    plt.close()

    # 3. Top 10 countries excluding UK
    non_uk = country[
        country["Country"].str.casefold() != "united kingdom"
    ].head(10)

    plt.figure(figsize=(10, 6))

    non_uk_plot = non_uk.sort_values("Revenue")

    plt.barh(non_uk_plot["Country"], non_uk_plot["Revenue"])

    plt.title("Top 10 Countries by Revenue (Excluding United Kingdom)")
    plt.xlabel("Revenue")
    plt.ylabel("Country")

    plt.tight_layout()

    plt.savefig(figures / "top_countries_excluding_uk.png", dpi=180)
    plt.close()

    # 4. Revenue distribution (1st–99th percentile)
    # Filter first, then calculate the histogram using filtered data.

    revenue = data["LineRevenue"].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    lower, upper = revenue.quantile([0.01, 0.99])

    revenue_middle = revenue[
        (revenue >= lower) & (revenue <= upper)
    ]

    plt.figure(figsize=(10, 6))

    plt.hist(
        revenue_middle,
        bins=40,
        edgecolor="white",
        linewidth=0.5
    )
    plt.xscale("log")
    plt.title("Revenue Distribution (1st–99th Percentile, Log Scale)")
    plt.xlabel("Transaction-line revenue (log scale)")
    plt.ylabel("Frequency")

    plt.tight_layout()

    # Save only one histogram
    plt.savefig(
        figures / "line_revenue_distribution_1_99_percentile.png",
        dpi=180
    )

    plt.close()

    # Remove the old duplicate graph if it exists
    duplicate_graph = figures / "line_revenue_distribution.png"

    if duplicate_graph.exists():
        duplicate_graph.unlink()

    # 5. Top 10 merchandise products by revenue
    plt.figure(figsize=(11, 7))

    product_plot = top_products.head(10).sort_values("Revenue")

    plt.barh(
        product_plot["Description"],
        product_plot["Revenue"]
    )

    plt.title("Top 10 Merchandise Products by Revenue")
    plt.xlabel("Revenue")
    plt.ylabel("Merchandise product")

    plt.tight_layout()

    plt.savefig(figures / "top_products_revenue.png", dpi=180)
    plt.close()

    # 6. Merchandise filter audit
    pd.DataFrame([{
        "input_sales_lines": len(data),
        "merchandise_sales_lines": len(merchandise),
        "excluded_non_merchandise_lines": len(data) - len(merchandise),
        "exclusion_pattern": NON_MERCHANDISE_PATTERN
    }]).to_csv(
        tables / "merchandise_filter_audit.csv",
        index=False
    )

    return {
        "monthly": monthly,
        "country": country,
        "top_products": top_products,
        "merchandise_products": merchandise_products,
        "merchandise_sales": merchandise
    }
