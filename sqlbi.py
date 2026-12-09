"""SQL (SQLite) star schema + Power BI kit for SALESIQ."""
import io
import json
import re
import sqlite3
import tempfile
import zipfile
import os

import pandas as pd


def star_schema(df: pd.DataFrame) -> dict:
    """Split the cleaned flat data into a star schema (1 fact + 4 dimensions)."""
    d = df.copy()
    d["day"] = d["date"].dt.normalize()
    dd = pd.DataFrame({"date": sorted(d["day"].unique())})
    dd["date"] = pd.to_datetime(dd["date"])
    dd.insert(0, "date_key", dd["date"].dt.strftime("%Y%m%d").astype(int))
    dd["year"], dd["quarter"] = dd["date"].dt.year, dd["date"].dt.quarter
    dd["month_num"], dd["month_name"] = dd["date"].dt.month, dd["date"].dt.strftime("%B")
    dd["year_month"] = dd["date"].dt.strftime("%Y-%m")
    dd["date"] = dd["date"].dt.strftime("%Y-%m-%d")

    def dim(cols, key):
        t = d[cols].drop_duplicates().reset_index(drop=True)
        t.insert(0, key, range(1, len(t) + 1))
        return t

    dp, dc, dr = dim(["product", "category"], "product_id"), dim(["customer", "segment"], "customer_id"), dim(["region"], "region_id")
    f = (d.merge(dp, on=["product", "category"]).merge(dc, on=["customer", "segment"]).merge(dr, on="region"))
    f["date_key"] = f["day"].dt.strftime("%Y%m%d").astype(int)
    fact = f[["order_id", "date_key", "product_id", "customer_id", "region_id", "quantity", "revenue", "profit"]]
    return {"dim_date": dd, "dim_product": dp, "dim_customer": dc, "dim_region": dr, "fact_sales": fact}


VIEWS = """
CREATE VIEW v_monthly AS
SELECT d.year_month, ROUND(SUM(f.revenue), 2) AS revenue, ROUND(SUM(f.profit), 2) AS profit, COUNT(DISTINCT f.order_id) AS orders
FROM fact_sales f JOIN dim_date d ON d.date_key = f.date_key GROUP BY d.year_month;

CREATE VIEW v_product_performance AS
SELECT p.product, p.category, SUM(f.quantity) AS units, ROUND(SUM(f.revenue), 2) AS revenue, ROUND(SUM(f.profit), 2) AS profit,
       ROUND(100.0 * SUM(f.profit) / NULLIF(SUM(f.revenue), 0), 1) AS margin_pct
FROM fact_sales f JOIN dim_product p ON p.product_id = f.product_id GROUP BY p.product, p.category;
"""


def build_db(df: pd.DataFrame) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    for name, t in star_schema(df).items():
        t.to_sql(name, conn, index=False)
    conn.executescript(VIEWS)
    conn.execute("CREATE INDEX ix_fact_date ON fact_sales(date_key)")
    return conn


def run_sql(conn, q: str) -> pd.DataFrame:
    q = q.strip().rstrip(";").strip()
    if ";" in q or not re.match(r"(?is)^(select|with)\b", q):
        raise ValueError("Only a single SELECT (or WITH ... SELECT) query is allowed.")
    conn.execute("PRAGMA query_only = ON")
    return pd.read_sql_query(q, conn)


PRESETS = {
    "Monthly revenue and profit": """SELECT d.year_month, ROUND(SUM(f.revenue), 2) AS revenue, ROUND(SUM(f.profit), 2) AS profit
FROM fact_sales f
JOIN dim_date d ON d.date_key = f.date_key
GROUP BY d.year_month
ORDER BY d.year_month""",
    "Month-over-month growth (LAG)": """WITH m AS (
  SELECT d.year_month, SUM(f.revenue) AS revenue
  FROM fact_sales f JOIN dim_date d ON d.date_key = f.date_key
  GROUP BY d.year_month)
SELECT year_month, ROUND(revenue, 2) AS revenue,
       ROUND(100.0 * (revenue - LAG(revenue) OVER (ORDER BY year_month)) / LAG(revenue) OVER (ORDER BY year_month), 1) AS mom_growth_pct
FROM m ORDER BY year_month""",
    "Category profitability": """SELECT p.category, ROUND(SUM(f.revenue), 2) AS revenue, ROUND(SUM(f.profit), 2) AS profit,
       ROUND(100.0 * SUM(f.profit) / SUM(f.revenue), 1) AS margin_pct
FROM fact_sales f JOIN dim_product p ON p.product_id = f.product_id
GROUP BY p.category
ORDER BY profit DESC""",
    "Region ranking (RANK)": """SELECT r.region, ROUND(SUM(f.revenue), 2) AS revenue,
       RANK() OVER (ORDER BY SUM(f.revenue) DESC) AS revenue_rank,
       ROUND(100.0 * SUM(f.revenue) / SUM(SUM(f.revenue)) OVER (), 1) AS share_pct
FROM fact_sales f JOIN dim_region r ON r.region_id = f.region_id
GROUP BY r.region
ORDER BY revenue_rank""",
    "Top 10 customers by revenue": """SELECT c.customer, COUNT(DISTINCT f.order_id) AS orders, ROUND(SUM(f.revenue), 2) AS revenue
FROM fact_sales f JOIN dim_customer c ON c.customer_id = f.customer_id
GROUP BY c.customer
ORDER BY revenue DESC
LIMIT 10""",
    "Loss-making products": """SELECT product, category, units, revenue, profit
FROM v_product_performance
WHERE profit < 0
ORDER BY profit""",
    "Repeat vs one-time customers": """WITH o AS (
  SELECT c.customer, COUNT(DISTINCT f.order_id) AS orders
  FROM fact_sales f JOIN dim_customer c ON c.customer_id = f.customer_id
  GROUP BY c.customer)
SELECT CASE WHEN orders > 1 THEN 'Repeat' ELSE 'One-time' END AS customer_type, COUNT(*) AS customers
FROM o GROUP BY customer_type""",
}

DAX = """// SALESIQ measures. Paste each into Power BI Desktop: Modeling > New measure.
// Tables: fact_sales, dim_date, dim_product, dim_customer, dim_region

Total Revenue = SUM ( fact_sales[revenue] )
Total Profit = SUM ( fact_sales[profit] )
Total Orders = DISTINCTCOUNT ( fact_sales[order_id] )
Units Sold = SUM ( fact_sales[quantity] )
Average Order Value = DIVIDE ( [Total Revenue], [Total Orders] )
Profit Margin % = DIVIDE ( [Total Profit], [Total Revenue] )

Revenue PY = CALCULATE ( [Total Revenue], SAMEPERIODLASTYEAR ( dim_date[date] ) )
Revenue YoY % = DIVIDE ( [Total Revenue] - [Revenue PY], [Revenue PY] )
Revenue Prev Month = CALCULATE ( [Total Revenue], DATEADD ( dim_date[date], -1, MONTH ) )
Revenue MoM % = DIVIDE ( [Total Revenue] - [Revenue Prev Month], [Revenue Prev Month] )

Customers = DISTINCTCOUNT ( dim_customer[customer] )
Avg Revenue per Customer = DIVIDE ( [Total Revenue], [Customers] )
Revenue Share % = DIVIDE ( [Total Revenue], CALCULATE ( [Total Revenue], ALL ( dim_region ) ) )
Region Rank = RANKX ( ALL ( dim_region[region] ), [Total Revenue], , DESC )
Loss-making Products =
    COUNTROWS ( FILTER ( VALUES ( dim_product[product] ), [Total Profit] < 0 ) )
"""

README = """# SALESIQ Power BI kit

Files
- fact_sales.csv, dim_date.csv, dim_product.csv, dim_customer.csv, dim_region.csv : star schema
- salesiq.db : the same tables as a SQLite database (plus views v_monthly, v_product_performance)
- queries.sql : example SQL (SQLite)
- measures.dax : DAX measures
- salesiq_theme.json : Power BI theme in the SALESIQ colours

Steps in Power BI Desktop
1. Home > Get data > Text/CSV: load all five CSV files (or use Get data > Folder).
2. Model view: create relationships (many-to-one, single direction) from fact_sales to
   dim_date[date_key], dim_product[product_id], dim_customer[customer_id], dim_region[region_id].
3. Select dim_date > Table tools > Mark as date table, using the [date] column. Set [date] type to Date.
4. View > Themes > Browse for themes > salesiq_theme.json.
5. Modeling > New measure: paste each measure from measures.dax.
6. Build pages that mirror the dashboard: KPI cards (Total Revenue, Total Profit, Orders, Units,
   AOV, Margin), a line chart of Total Revenue by dim_date[year_month], a donut by dim_product[category],
   a bar chart by dim_region[region], and a table by dim_product[product]. Add slicers for
   year, region, category and segment.

Using SQL Server or PostgreSQL instead: load the CSVs into tables with the same names, then run
queries.sql after replacing SQLite-only functions (none are used except strftime in the view files).
"""


def theme(c1: str, c2: str) -> str:
    return json.dumps({"name": "SalesIQ", "dataColors": [c1, c2, "#172554", "#60A5FA", "#FDBA74", "#64748B", "#16A34A", "#9333EA"],
                       "background": "#FFFFFF", "foreground": "#000000", "tableAccent": c1, "good": "#16A34A",
                       "bad": "#DC2626", "neutral": c2, "maximum": "#172554", "center": c1, "minimum": c2}, indent=2)


def db_bytes(conn) -> bytes:
    try:
        return conn.serialize()
    except AttributeError:
        fd, path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        out = sqlite3.connect(path)
        conn.backup(out)
        out.close()
        data = open(path, "rb").read()
        os.remove(path)
        return data


def bundle(df, conn, c1="#2563EB", c2="#F97316") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, t in star_schema(df).items():
            z.writestr(f"{name}.csv", t.to_csv(index=False))
        z.writestr("salesiq.db", db_bytes(conn))
        z.writestr("queries.sql", VIEWS + "\n" + "\n\n".join(f"-- {k}\n{v};" for k, v in PRESETS.items()))
        z.writestr("measures.dax", DAX)
        z.writestr("salesiq_theme.json", theme(c1, c2))
        z.writestr("README.md", README)
    return buf.getvalue()
