from pathlib import Path
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

NON_MERCHANDISE_PATTERN = (
    r"\b(?:postage|dotcom|manual|carriage|bank charges?|discount|"
    r"amazon fee|adjustment|check|fee|samples?)\b"
)

def mine_associations(
    sales: pd.DataFrame,
    output_dir: str,
    country: str = "United Kingdom",
    min_support: float = 0.01,
    max_items: int = 80
):
    """Mine merchandise co-purchases from invoice baskets in the selected country."""
    data = sales[sales["Country"].eq(country)].copy()
    data = data.dropna(subset=["InvoiceNo", "Description"])
    data = data[~data["InvoiceNo"].astype(str).str.startswith("C")]
    data = data[
        ~data["Description"].str.contains(
            NON_MERCHANDISE_PATTERN, case=False, regex=True, na=False
        )
    ]

    if data.empty:
        raise ValueError(f"No valid merchandise sales found for country: {country}")

    popular = data["Description"].value_counts().head(max_items).index
    data = data[data["Description"].isin(popular)]
    basket = (
        data.groupby(["InvoiceNo", "Description"])["Quantity"]
        .sum().unstack(fill_value=0)
    ).gt(0)

    if basket.empty or basket.shape[1] < 2:
        raise ValueError("Not enough merchandise products/invoices for association mining.")

    frequent = apriori(
        basket, min_support=min_support, use_colnames=True,
        max_len=3, low_memory=True
    )
    if frequent.empty:
        rules = pd.DataFrame(columns=[
            "antecedents", "consequents", "antecedent support",
            "consequent support", "support", "confidence", "lift"
        ])
    else:
        rules = association_rules(frequent, metric="confidence", min_threshold=0.1)
        if not rules.empty:
            rules = rules.sort_values(
                ["lift", "confidence", "support"], ascending=False
            )

    out = Path(output_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    itemsets_export = frequent.copy()
    if not itemsets_export.empty:
        itemsets_export["itemsets"] = itemsets_export["itemsets"].apply(
            lambda values: ", ".join(sorted(values))
        )
    itemsets_export.to_csv(out / "tables/frequent_itemsets.csv", index=False)

    rules_export = rules.copy()
    if not rules_export.empty:
        for column in ["antecedents", "consequents"]:
            rules_export[column] = rules_export[column].apply(
                lambda values: ", ".join(sorted(values))
            )
    rules_export.to_csv(out / "tables/association_rules.csv", index=False)

    pd.DataFrame([{
        "country": country,
        "invoice_baskets": len(basket),
        "merchandise_products_considered": basket.shape[1],
        "minimum_support": min_support,
        "max_products": max_items,
        "frequent_itemsets": len(frequent),
        "association_rules": len(rules)
    }]).to_csv(out / "tables/association_mining_audit.csv", index=False)

    return basket, frequent, rules
