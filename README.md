# B141 Data Mining – Online Retail

This project provides reproducible Python workflow for analysing the UCI Online Retail transaction dataset.

## 1. Project structure

```text
B141_Online_Retail_Project/
├── dataset/
│   └── OnlineRetail.csv
├── src/
│   ├── __init__.py
│   ├── data_loading.py
│   ├── preprocessing.py
│   ├── exploratory_analysis.py
│   ├── customer_segmentation.py
│   ├── association_mining.py
│   └── evaluation.py
├── outputs/
│   ├── figures/
│   └── tables/
├── run_pipeline.py
├── requirements.txt
└── README.md
```

## 2. Dataset setup

Place the supplied CSV in `dataset/` and name it `OnlineRetail.csv`.

The uploaded file was inspected before preparing this project and contains 541,909 rows and 8 columns. The script expects the original Online Retail column names:
`InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`.

## 3. Install dependencies

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:
```bash
source .venv/bin/activate
```

Then:
```bash
pip install -r requirements.txt
```

## 4. Run

From the project root:
```bash
python run_pipeline.py
```

The script writes cleaned data, analysis tables, model metrics and figures into `outputs/`.

## 5. Analytical decisions

- Original rows are retained in the audit dataset; exact duplicate rows are removed for the cleaned dataset.
- Invoice numbers beginning with `C` are treated as cancellation/return records.
- Negative quantities and zero/negative prices are not silently discarded from the audit. They are summarised separately. Revenue and product-basket analysis use valid positive sales lines only.
- Missing `CustomerID` values are retained for general sales analysis but excluded from customer-level RFM analysis.
- Monetary value is calculated as `Quantity × UnitPrice`.
- RFM frequency is the number of distinct invoices, not the number of line items.
- Customer segmentation uses log-transformed RFM values and standardisation. The selected K is the best silhouette score among the tested values; inspect the metrics and cluster profiles before interpreting the segments.
- Association mining is performed on UK sales invoices by default to keep the basket analysis focused and computationally manageable. The support threshold and item limit can be adjusted in `run_pipeline.py`.

## 6. Important interpretation notes

This is an exploratory data mining workflow, not proof of causation. The dataset covers a limited historical period (December 2010–December 2011). Discuss this limitation in the report. Check the module's rules on permitted AI assistance and ensure you understand and can explain every implementation decision.


## Graph and association-mining improvements

- Revenue histogram: filter to the 1st–99th percentile first, then calculate histogram bins from the filtered values.
- Country comparison: create a logarithmic-scale top-10 chart and a separate top-10 comparison excluding the United Kingdom.
- Product ranking: exclude non-merchandise/service descriptions such as postage, DOTCOM POSTAGE, manual entries, fees, discounts and carriage. Review `merchandise_filter_audit.csv` and `merchandise_product_sales.csv`.
- Association mining: apply the same non-merchandise filter before building invoice baskets.

## Verification status

Python source files are syntax-checked before delivery. Run the complete pipeline after installing `requirements.txt`, including `mlxtend`. The full Apriori execution is not claimed as verified unless the pipeline completes successfully on your machine. Review all audit tables and generated figures before reporting findings.
