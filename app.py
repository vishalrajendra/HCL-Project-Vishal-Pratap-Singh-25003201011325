"""SALESIQ - Sales Performance Analytics Dashboard (Streamlit + Pandas + Plotly)."""
import html
import io
import re
import zipfile

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import sqlbi

st.set_page_config(page_title="SALESIQ", page_icon="📊", layout="wide")
NAVY, GREEN, RED = "#172554", "#16A34A", "#DC2626"
BLUE = st.session_state.get("c1", "#2563EB")
ORANGE = st.session_state.get("c2", "#F97316")
SEQ = [BLUE, ORANGE, NAVY, "#60A5FA", "#FDBA74", "#64748B", GREEN, "#9333EA"]
CHARTS = {
    "Monthly revenue": "p", "Revenue trend: year over year": "ps", "Revenue by category": "p",
    "Revenue and profit by region": "ps", "Revenue vs profit by product": "p", "Monthly sales distribution": "p",
    "Top 10 by units sold": ["#2563EB"], "Bottom 10 by units sold": ["#EA580C"], "Most profitable": ["#16A34A"], "Category revenue": ["#9333EA"],
    "Returning vs one-time customers": "ps", "Revenue by segment": "p", "Purchase frequency (orders per customer)": "p",
    "Revenue by region": ["#2563EB"], "Profit by region": ["#EA580C"], "Orders by region": ["#9333EA"], "Contribution to revenue": ["#0D9488"]}
PAGES = ["Overview", "Sales Analytics", "Product Performance", "Customer Insights",
         "Regional Analysis", "Business Insights", "SQL & Power BI", "Reports & Downloads", "Settings"]
ICONS = ["▦", "↗", "◫", "◉", "◎", "✦", "⌗", "⇩", "⚙"]
LABELS = [f"{i}  {p}" for i, p in zip(ICONS, PAGES)]
KEY_COLORS = { 
    "b_upload": "#DC2626", "b_apply": "#16A34A", "b_reset": "#4F46E5", "b_clear": "#EA580C",
    "b_reset_cc": "#2563EB", "b_cache": "#0D9488", "b_sample": "#9333EA", "b_reset_all": "#DC2626",
    "dl_cleaned": "#16A34A", "b_map": "#DB2777",
    "dl_filtered": "#2563EB", "dl_md": "#EA580C", "dl_chart": "#16A34A", "dl_zip": "#9333EA",
    "dl_result": "#0D9488", "dl_kit": "#DC2626", "dl_dax": "#2563EB", "dl_theme": "#B45309",
    "b_use": "#16A34A"}
ALIASES = {
    "date": ["date", "order date", "order_date", "orderdate", "invoice date"],
    "order_id": ["order id", "order_id", "orderid", "invoice", "invoice no"],
    "customer": ["customer", "customer name", "customer_name", "customer id", "customer_id"],
    "segment": ["segment", "customer segment", "customer_segment"],
    "region": ["region", "state", "country", "market"],
    "category": ["category", "product category", "product_category"],
    "product": ["product", "product name", "product_name", "item"],
    "quantity": ["quantity", "units", "units sold", "qty"],
    "revenue": ["revenue", "sales", "total sales", "amount", "total_revenue"],
    "profit": ["profit", "net profit", "margin amount"],
}

def sample_data(n=4000, seed=42):
    r = np.random.default_rng(seed)
    cats = {"Technology": ["Laptop", "Monitor", "Headset", "Webcam", "Dock"],
            "Furniture": ["Desk", "Chair", "Bookcase", "Lamp", "Cabinet"],
            "Office Supplies": ["Binders", "Paper", "Pens", "Labels", "Storage Box"]}
    rows = [(c, p) for c, ps in cats.items() for p in ps]
    price = {p: r.uniform(15, 900) for _, p in rows}
    idx = r.integers(0, len(rows), n)
    d = pd.DataFrame({
        "date": pd.Timestamp("2024-01-01") + pd.to_timedelta(r.integers(0, 730, n), "D"),
        "order_id": [f"ORD-{i:05d}" for i in range(n)],
        "customer": [f"Customer {i}" for i in r.integers(1, 450, n)],
        "segment": r.choice(["Consumer", "Corporate", "Home Office"], n, p=[.5, .33, .17]),
        "region": r.choice(["West", "East", "Central", "South"], n, p=[.32, .29, .22, .17]),
        "category": [rows[i][0] for i in idx], "product": [rows[i][1] for i in idx],
        "quantity": r.integers(1, 10, n)})
    d["revenue"] = (d["product"].map(price) * d["quantity"] * r.uniform(.8, 1.1, n)).round(2)
    d["revenue"] *= 1 + .25 * np.sin((d["date"].dt.month - 3) / 12 * 2 * np.pi)
    d["profit"] = (d["revenue"] * r.normal(.16, .12, n)).round(2)
    return d


def read_any(f):
    """Read CSV/TSV/TXT, Excel, JSON or Parquet into a DataFrame."""
    ext = f.name.rsplit(".", 1)[-1].lower()
    if ext in ("xlsx", "xlsm", "xls"):
        return pd.read_excel(f)
    if ext == "json":
        try:
            return pd.read_json(f)
        except ValueError:
            f.seek(0)
            return pd.read_json(f, lines=True)
    if ext == "parquet":
        return pd.read_parquet(f)
    try:
        return pd.read_csv(f, sep=None, engine="python")
    except UnicodeDecodeError:
        f.seek(0)
        return pd.read_csv(f, sep=None, engine="python", encoding="latin-1")


@st.cache_data(show_spinner=False)
def clean(raw: pd.DataFrame, override=None):
    """Map columns, clean, and return (df, report)."""
    low = {c.strip().lower(): c for c in raw.columns}
    mapping = {}
    for k, al in ALIASES.items():
        for a in al:
            if a in low:
                mapping[k] = low[a]
                break
    for k, v in (override or {}).items():
        if v in raw.columns:
            mapping[k] = v
        else:
            mapping.pop(k, None)
    missing = [k for k in ("date", "revenue") if k not in mapping]
    if missing:
        err = ValueError(f"Could not find required column(s): {', '.join(missing)}. "
                         f"Columns found: {', '.join(map(str, raw.columns))}")
        err.missing = missing
        raise err
    df = raw[list(mapping.values())].rename(columns={v: k for k, v in mapping.items()}).copy()
    rep = {"rows_in": len(raw), "mapping": mapping, "missing": raw.isna().sum().to_dict()}
    n0 = len(df)
    df = df.drop_duplicates()
    rep["duplicates"] = n0 - len(df)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ("revenue", "profit", "quantity"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    n1 = len(df)
    df = df.dropna(subset=["date", "revenue"])
    rep["dropped_invalid"] = n1 - len(df)
    for c in ("profit", "quantity"):
        if c in df:
            df[c] = df[c].fillna(df[c].median())
    if "quantity" not in df:
        df["quantity"] = 1
    for c, default in (("profit", np.nan), ("segment", "Unknown"), ("region", "Unknown"),
                       ("category", "Unknown"), ("product", "Unknown"),
                       ("customer", "Unknown"), ("order_id", None)):
        if c not in df:
            df[c] = default if c != "order_id" else np.arange(len(df)).astype(str)
        elif not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].fillna("Unknown").astype(str)
    q1, q3 = df["revenue"].quantile([.25, .75])
    rep["outliers"] = int(((df["revenue"] < q1 - 1.5 * (q3 - q1)) | (df["revenue"] > q3 + 1.5 * (q3 - q1))).sum())
    rep["has_profit"] = bool(df["profit"].notna().any())
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    df["year"] = df["date"].dt.year
    return df.reset_index(drop=True), rep


def kpis(d):
    rev, prof = d["revenue"].sum(), d["profit"].sum()
    orders = d["order_id"].nunique()
    return {"Total Revenue": rev, "Total Profit": prof, "Total Orders": orders,
            "Units Sold": d["quantity"].sum(), "Average Order Value": rev / orders if orders else 0,
            "Profit Margin": prof / rev * 100 if rev else 0}


def sym():
    return st.session_state.get("cur_sym", "$")


def money(v):
    if st.session_state.get("compact"):
        for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
            if abs(v) >= div:
                return f"{sym()}{v / div:.1f}{suf}"
    return f"{sym()}{v:,.0f}"


def fmt(k, v):
    if k == "Profit Margin":
        return f"{v:.1f}%"
    if k in ("Total Orders", "Units Sold"):
        return f"{v:,.0f}"
    return money(v)

def css(dark):
    bg, card, text, sub, line = (("#0B1220", "#111B2E", "#FFFFFF", "#CBD5E1", "#1E2A44") if dark
                                 else ("#F8FAFC", "#FFFFFF", "#000000", "#475569", "#E2E8F0"))
    keyed = "\n".join(f".st-key-{k} {{ --b:{c}; }}" for k, c in KEY_COLORS.items())
    btn = ('[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"], '
           '[data-testid="stBaseButton-primaryFormSubmit"], [data-testid="stBaseButton-secondaryFormSubmit"], '
           '.stButton > button, .stDownloadButton > button')
    st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {{ font-family:'Plus Jakarta Sans',sans-serif; }}
.stApp {{ background:{bg}; color:{text}; }}
header[data-testid="stHeader"] {{ background:transparent; }}
header[data-testid="stHeader"] * {{ color:{text} !important; }}
[data-testid="stMain"] ::placeholder {{ color:{sub} !important; opacity:1; }}
[data-testid="stSidebar"] {{ background:{NAVY}; }}
[data-testid="stSidebar"] * {{ color:#E2E8F0; }}
[data-testid="stSidebar"] .stRadio label {{ padding:9px 12px; border-radius:8px; transition:background .15s; width:100%; }}
[data-testid="stSidebar"] .stRadio label:hover {{ background:rgba(255,255,255,.08); }}
[data-testid="stSidebar"] .stRadio label:has(input:checked) {{ background:{BLUE}; }}
[data-testid="stSidebar"] .stRadio [role="radiogroup"] > label > div:first-child {{ display:none; }}
.logo {{ font-weight:800; font-size:1.5rem; letter-spacing:.04em; color:#fff; padding:4px 12px 14px; }}
.logo b {{ color:{ORANGE}; }}
h1,h2,h3,h4 {{ color:{text}; letter-spacing:-.01em; }}
.kpi {{ background:{card}; border:1px solid {line}; border-radius:14px; padding:18px 20px;
  box-shadow:0 1px 3px rgba(15,23,42,.06); transition:box-shadow .2s, transform .2s; margin-bottom:14px; }}
.kpi:hover {{ box-shadow:0 8px 20px rgba(15,23,42,.12); transform:translateY(-2px); }}
.kpi .l {{ color:{sub}; font-size:.82rem; font-weight:600; }}
.kpi .v {{ font-size:1.9rem; font-weight:800; color:{text}; line-height:1.2; }}
.kpi .d {{ font-size:.8rem; font-weight:600; }}
.up {{ color:{GREEN}; }} .down {{ color:{RED}; }}
.panel {{ background:{card}; border:1px solid {line}; border-radius:14px; padding:16px 20px; margin-bottom:12px; }}
.insight {{ border-left:4px solid {ORANGE}; background:{card}; border-radius:10px; padding:12px 16px; margin-bottom:10px; border:1px solid {line}; border-left:4px solid {ORANGE}; }}
.rec {{ border-left:4px solid {BLUE}; background:{card}; border-radius:10px; padding:12px 16px; margin-bottom:10px; border:1px solid {line}; border-left:4px solid {BLUE}; }}
.sub {{ color:{sub}; font-size:.9rem; }}
.chip {{ display:inline-block; background:{BLUE}22; color:{BLUE}; border-radius:999px; padding:3px 12px; font-size:.78rem; font-weight:600; margin:0 6px 6px 0; }}
.stButton>button, .stDownloadButton>button {{ border-radius:8px; font-weight:600; }}

[data-testid="stSidebar"] [data-baseweb="select"] > div, [data-testid="stSidebar"] [data-baseweb="input"] > div,
[data-testid="stSidebar"] [data-baseweb="input"] input {{ background:rgba(255,255,255,.08) !important; color:#fff !important; border-color:rgba(255,255,255,.2) !important; }}
[data-testid="stSidebar"] [data-baseweb="tag"] {{ background:{BLUE} !important; }}
[data-testid="stSidebar"] svg {{ fill:#E2E8F0; }}
[data-testid="stMain"] [data-testid="stMetricValue"], [data-testid="stMain"] [data-testid="stMetricLabel"] p,
[data-testid="stMain"] [data-testid="stWidgetLabel"] p, [data-testid="stMain"] [data-testid="stCaptionContainer"] p,
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p, [data-testid="stMain"] [data-testid="stFileUploader"] small,
[data-testid="stMain"] [data-testid="stExpander"] summary p {{ color:{text}; }}
[data-testid="stMain"] [data-baseweb="select"] > div, [data-testid="stMain"] [data-baseweb="input"] > div,
[data-testid="stMain"] [data-testid="stFileUploaderDropzone"], [data-testid="stMain"] [data-testid="stExpander"] {{ background:{card} !important; color:{text} !important; border-color:{line} !important; }}
[data-testid="stMain"] input {{ color:{text} !important; background:{card} !important; }}
[data-testid="stMain"] [data-baseweb="base-input"] {{ background:{card} !important; border-radius:8px; }}
[data-testid="stMain"] [data-testid="stAlert"] {{ background:{card} !important; border:1px solid {line}; }}
[data-testid="stMain"] [data-testid="stAlert"] * {{ color:{text} !important; }}
[data-testid="stDataFrame"] {{ {"filter:invert(1) hue-rotate(180deg);" if dark else ""} }}
{keyed}
/* buttons: own color per button, white text; white with black text on hover or tap */
:is({btn}) {{ background:var(--b,{BLUE}) !important; color:#FFFFFF !important; border:1px solid var(--b,{BLUE}) !important; font-weight:600; transition:background .15s, color .15s; }}
:is({btn}) * {{ color:inherit !important; }}
:is({btn}):hover, :is({btn}):active {{ background:#FFFFFF !important; color:#000000 !important; border:1px solid var(--b,{BLUE}) !important; }}
:is({btn}):hover *, :is({btn}):active * {{ color:#000000 !important; }}
/* SQL editor: white text on navy */
[data-testid="stTextArea"] [data-baseweb="textarea"], [data-testid="stTextArea"] [data-baseweb="base-input"] {{ background:{NAVY} !important; border-color:{NAVY} !important; }}
[data-testid="stMain"] [data-testid="stTextArea"] textarea {{ background:{NAVY} !important; color:#FFFFFF !important; -webkit-text-fill-color:#FFFFFF !important; caret-color:#FFFFFF; font-family:ui-monospace, Consolas, "Courier New", monospace; font-size:.9rem; }}
@media (max-width:768px) {{ .kpi .v {{ font-size:1.5rem; }} }}
</style>""", unsafe_allow_html=True)


def notice(kind, msg):
    """Message box with white text; background differs for light and dark theme."""
    pal = {"error": ("#B91C1C", "#7F1D1D"), "warning": ("#B45309", "#78350F"),
           "info": ("#1D4ED8", "#1E3A8A"), "success": ("#15803D", "#14532D")}
    bg = pal[kind][1 if st.session_state.get("dark") else 0]
    st.markdown(f'<div style="background:{bg};color:#FFFFFF;padding:14px 18px;border-radius:10px;'
                f'margin-bottom:12px;line-height:1.5">{html.escape(str(msg))}</div>', unsafe_allow_html=True)


def hex_rgba(c, a=.35):
    c = c.lstrip("#")
    return f"rgba({int(c[0:2], 16)},{int(c[2:4], 16)},{int(c[4:6], 16)},{a})"


def apply_colors(fig, cols):
    for i, tr in enumerate(fig.data):
        if tr.type in ("pie", "treemap"):
            tr.marker.colors = cols + SEQ
            break
        if i >= len(cols):
            break
        if tr.type in ("bar", "histogram"):
            tr.marker.color = cols[i]
        else:
            tr.line.color = cols[i]
            tr.marker.color = cols[i]
            if tr.fill:
                tr.fillcolor = hex_rgba(cols[i])


def style(fig, dark, h=340):
    custom = st.session_state.get("cc", {}).get(fig.layout.title.text)
    if custom:
        apply_colors(fig, list(custom))
    tc = "#FFFFFF" if dark else "#000000"
    fig.update_layout(height=h, margin=dict(l=8, r=16, t=60, b=16), colorway=SEQ,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Plus Jakarta Sans", color=tc),
                      title_font=dict(color=tc, size=16), title_x=0, title_xanchor="left", title_pad=dict(l=4),
                      uniformtext=dict(minsize=11, mode="hide"),
                      legend=dict(orientation="h", y=-.2, font=dict(color=tc), title_font=dict(color=tc)),
                      hoverlabel=dict(font_size=13))
    for tr in fig.data:
        if tr.type in ("pie", "treemap"):
            tr.textfont = dict(color="#FFFFFF", size=13)
            if tr.type == "pie":
                tr.textposition = "inside"
    fig.update_xaxes(automargin=True, title_standoff=10, gridcolor="rgba(148,163,184,.2)", tickfont=dict(color=tc), title_font=dict(color=tc))
    fig.update_yaxes(automargin=True, title_standoff=10, gridcolor="rgba(148,163,184,.2)", tickfont=dict(color=tc), title_font=dict(color=tc))
    fig.update_coloraxes(colorbar_tickfont_color=tc)
    return fig


def chart(fig, dark, h=340):
    h = int(h * st.session_state.get("scale", 100) / 100)
    fig = style(fig, dark, h)
    if st.session_state.get("_collect"):
        st.session_state.figs[fig.layout.title.text] = fig
        return
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"displaylogo": False})


def spark(vals, color):
    if not st.session_state.get("spark", True):
        return ""
    if len(vals) < 2:
        return ""
    v = np.array(vals, float)
    rng = (v.max() - v.min()) or 1
    pts = " ".join(f"{i * 100 / (len(v) - 1):.1f},{28 - (x - v.min()) / rng * 24:.1f}" for i, x in enumerate(v))
    return f'<svg viewBox="0 0 100 30" width="100%" height="30" preserveAspectRatio="none"><polyline fill="none" stroke="{color}" stroke-width="2" points="{pts}"/></svg>'


def kpi_cards(cur, prev, d):
    ts = d.groupby("month")
    series = {"Total Revenue": ts["revenue"].sum(), "Total Profit": ts["profit"].sum(),
              "Total Orders": ts["order_id"].nunique(), "Units Sold": ts["quantity"].sum()}
    series["Average Order Value"] = series["Total Revenue"] / series["Total Orders"]
    series["Profit Margin"] = series["Total Profit"] / series["Total Revenue"] * 100
    cols = st.columns(3)
    for i, (k, v) in enumerate(cur.items()):
        p = prev.get(k) if prev else None
        if p:
            ch = (v - p) / abs(p) * 100 if k != "Profit Margin" else v - p
            up = ch >= 0
            unit = "pp" if k == "Profit Margin" else "%"
            delta = f'<span class="{"up" if up else "down"}">{"▲" if up else "▼"} {abs(ch):.1f}{unit}</span> <span class="sub">vs previous period ({fmt(k, p)})</span>'
        else:
            delta = '<span class="sub">No previous period to compare</span>'
        with cols[i % 3]:
            st.markdown(f'<div class="kpi"><div class="l">{k}</div><div class="v">{fmt(k, v)}</div>'
                        f'<div class="d">{delta}</div>{spark(series[k].tolist(), BLUE)}</div>', unsafe_allow_html=True)

def insights(d):
    ins, rec = [], []
    m = d.groupby("month")["revenue"].sum()
    if len(m):
        ins.append(f"Highest revenue month: **{m.idxmax():%b %Y}** ({sym()}{m.max():,.0f}); lowest: **{m.idxmin():%b %Y}** ({sym()}{m.min():,.0f}).")
        if len(m) > 2:
            z = (m - m.mean()) / (m.std() or 1)
            odd = z[abs(z) > 2]
            if len(odd):
                ins.append("Unusual months (>2 std dev from mean): " + ", ".join(f"{i:%b %Y}" for i in odd.index) + ".")
        if len(m) > 1:
            g = (m.iloc[-1] - m.iloc[-2]) / m.iloc[-2] * 100
            ins.append(f"Latest month revenue {'grew' if g >= 0 else 'declined'} **{abs(g):.1f}%** vs the month before.")
    if d["profit"].notna().any():
        c = d.groupby("category")["profit"].sum()
        ins.append(f"Most profitable category: **{c.idxmax()}** ({sym()}{c.max():,.0f} profit).")
        p = d.groupby("product")["profit"].sum()
        loss = p[p < 0]
        if len(loss):
            ins.append(f"**{len(loss)} product(s) lose money**, e.g. {', '.join(loss.sort_values().index[:3])}.")
            rec.append(f"Review pricing and discounts on loss-making products ({', '.join(loss.sort_values().index[:3])}); they cost {sym()}{abs(loss.sum()):,.0f} in total.")
        mg = d.groupby("category").apply(lambda x: x["profit"].sum() / x["revenue"].sum() * 100, include_groups=False)
        if len(mg) > 1:
            rec.append(f"Shift marketing toward **{mg.idxmax()}** (margin {mg.max():.1f}%) and rework the cost base of **{mg.idxmin()}** (margin {mg.min():.1f}%).")
    r = d.groupby("region")["revenue"].sum()
    if len(r) > 1:
        ins.append(f"Best region: **{r.idxmax()}** ({r.max() / r.sum() * 100:.1f}% of revenue); weakest: **{r.idxmin()}** ({r.min() / r.sum() * 100:.1f}%).")
        rec.append(f"Investigate why **{r.idxmin()}** trails; replicate what works in **{r.idxmax()}**.")
    oc = d.groupby("customer")["order_id"].nunique()
    if len(oc):
        rep = (oc > 1).mean() * 100
        top = d.groupby("customer")["revenue"].sum().nlargest(max(1, len(oc) // 10)).sum() / d["revenue"].sum() * 100
        ins.append(f"**{rep:.0f}%** of customers purchased more than once; the top 10% of customers generate **{top:.0f}%** of revenue.")
        rec.append("Launch a loyalty programme for repeat buyers and re-engage one-time customers." if rep < 60 else "Protect the high repeat rate with account management for top customers.")
    if len(m) > 3:
        rec.append(f"Plan inventory and campaigns around the peak ({m.idxmax():%B}) and run promotions in the low ({m.idxmin():%B}).")
    return ins, rec


@st.dialog("Upload your dataset")
def upload_dialog():
    st.caption("CSV, TSV, TXT, Excel, JSON or Parquet. It needs a date column and a revenue or sales column. "
               "You can fix column mapping later in Settings.")
    up = st.file_uploader("Choose a file", type=["csv", "tsv", "txt", "xlsx", "xlsm", "xls", "json", "parquet"],
                          label_visibility="collapsed")
    if not up:
        return
    try:
        raw = read_any(up)
        if raw.empty:
            raise ValueError("The file has no rows.")
    except Exception as e:
        notice("error", f"Could not read this file: {e}")
        return
    notice("success", f"Read {len(raw):,} rows and {raw.shape[1]} columns.")
    st.dataframe(raw.head(5), use_container_width=True)
    if st.button("Use this dataset", type="primary", key="b_use"):
        st.session_state.raw, st.session_state.flt, st.session_state.override = raw, {}, {}
        st.toast(f"Loaded {len(raw):,} rows", icon="✅")
        st.rerun()


def main():
    ss = st.session_state
    ss.setdefault("dark", False)
    ss.setdefault("raw", None)
    ss.setdefault("flt", {})
    ss.setdefault("override", {})
    ss.setdefault("page", "Overview")
    ss.setdefault("nav", LABELS[0])
    css(ss.dark)

    raw = ss.raw if ss.raw is not None else sample_data()
    ss.map_needed = False
    try:
        df, rep = clean(raw, ss.get("override"))
    except ValueError as e:
        notice("error", f"Dataset problem: {e}")
        ss.map_needed = True
        notice("info", "Showing sample data instead. Map your columns in Settings to use your file.")
        df, rep = clean(sample_data())

    if ss.get("no_out"):
        q1, q3 = df["revenue"].quantile([.25, .75])
        iqr = q3 - q1
        df = df[df["revenue"].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)]

    with st.sidebar:
        st.markdown('<div class="logo">SALES<b>IQ</b></div>', unsafe_allow_html=True)
        if st.button("＋ Upload data", type="primary", use_container_width=True, key="b_upload"):
            upload_dialog()
        page = PAGES[LABELS.index(st.radio("Navigate", LABELS, key="nav", label_visibility="collapsed"))]
        ss.page = page
        st.divider()
        st.markdown("**Filters**")
        lo, hi = df["date"].min().date(), df["date"].max().date()
        with st.form("filters"):
            dr = st.date_input("Date range", (lo, hi), min_value=lo, max_value=hi)
            yr = st.multiselect("Year", sorted(df["year"].unique()))
            mo = st.multiselect("Month", list(range(1, 13)), format_func=lambda x: pd.Timestamp(2000, x, 1).strftime("%B"))
            rg = st.multiselect("Region", sorted(df["region"].unique()))
            ct = st.multiselect("Category", sorted(df["category"].unique()))
            pr = st.multiselect("Product", sorted(df["product"].unique()))
            sg = st.multiselect("Customer segment", sorted(df["segment"].unique()))
            a, b = st.columns(2)
            ok = a.form_submit_button("Apply", type="primary", key="b_apply")
            rs = b.form_submit_button("Reset", key="b_reset")
        if ok:
            ss.flt = dict(dr=dr, yr=yr, mo=mo, rg=rg, ct=ct, pr=pr, sg=sg)
            st.toast("Filters applied", icon="✅")
        if rs:
            ss.flt = {}
            st.toast("Filters reset", icon="↺")
            st.rerun()
        st.toggle("Dark mode", key="dark")

    
    f, d = ss.flt, df
    chips = []
    if f:
        dr = f["dr"]
        if isinstance(dr, tuple) and len(dr) == 2:
            d = d[(d["date"].dt.date >= dr[0]) & (d["date"].dt.date <= dr[1])]
            if (dr[0], dr[1]) != (lo, hi):
                chips.append(f"{dr[0]} → {dr[1]}")
        for key, col in (("yr", "year"), ("mo", None), ("rg", "region"), ("ct", "category"), ("pr", "product"), ("sg", "segment")):
            if f[key]:
                d = d[d["date"].dt.month.isin(f[key])] if col is None else d[d[col].isin(f[key])]
                chips.append(f"{col or 'month'}: {len(f[key])} selected")

    
    h1, h2 = st.columns([3, 2])
    h1.markdown(f"<div class='sub'>Welcome Back, Analyst!</div><h2 style='margin:0'>{page}</h2>", unsafe_allow_html=True)
    q = h2.text_input("Search products or customers", placeholder="Search products or customers…", label_visibility="collapsed")
    if chips:
        st.markdown("".join(f"<span class='chip'>{c}</span>" for c in chips), unsafe_allow_html=True)
        if st.button("Clear all filters", key="b_clear"):
            ss.flt = {}
            st.rerun()

    if page == "Settings":
        return settings(df, rep)
    if d.empty:
        notice("warning", "No data matches these filters. Reset or widen them to see results.")
        return
    if q:
        d = d[d["product"].str.contains(q, case=False) | d["customer"].str.contains(q, case=False)]
        if d.empty:
            notice("warning", f"No rows match “{q}”.")
            return
    if not rep["has_profit"]:
        notice("warning", "Your dataset has no profit column, so profit metrics are unavailable.")

    
    span = d["date"].max() - d["date"].min() + pd.Timedelta(days=1)
    pdata = df[(df["date"] >= d["date"].min() - span) & (df["date"] < d["date"].min())]
    cur, prev = kpis(d), (kpis(pdata) if len(pdata) else None)

    {"Overview": overview, "Sales Analytics": sales, "Product Performance": products,
     "Customer Insights": customers, "Regional Analysis": regions,
     "Business Insights": business, "SQL & Power BI": sql_powerbi, "Reports & Downloads": reports}[page](d, cur, prev, ss.dark)


def overview(d, cur, prev, dark):
    kpi_cards(cur, prev, d)
    m = d.groupby("month")["revenue"].sum().reset_index()
    chart(px.area(m, x="month", y="revenue", title="Monthly revenue"), dark)
    ins, _ = insights(d)
    st.markdown("#### Key insights")
    for i in ins[:3]:
        st.markdown(f"<div class='insight'>{i}</div>", unsafe_allow_html=True)


def sales(d, cur, prev, dark):
    m = d.groupby(["year", d["date"].dt.month.rename("m")])["revenue"].sum().reset_index()
    m["year"] = m["year"].astype(str)
    fig = px.line(m, x="m", y="revenue", color="year", markers=True, title="Revenue trend: year over year",
                  labels={"m": "Month", "revenue": "Revenue"})
    tot = d.groupby("month")["revenue"].sum()
    mm = d.groupby(d["date"].dt.month)["revenue"].sum()
    for label, mth, c in (("Peak", mm.idxmax(), GREEN), ("Low", mm.idxmin(), RED)):
        fig.add_annotation(x=mth, y=mm[mth], text=label, showarrow=True, font=dict(color=c))
    fig.update_xaxes(tickmode="linear", dtick=1)
    chart(fig, dark, 380)
    a, b = st.columns(2)
    with a:
        c = d.groupby("category")["revenue"].sum().reset_index()
        fig = px.pie(c, names="category", values="revenue", hole=.62, title="Revenue by category")
        fig.add_annotation(text=f"<b>{sym()}{c['revenue'].sum():,.0f}</b><br>total", showarrow=False, font=dict(size=15))
        chart(fig, dark)
    with b:
        r = d.groupby("region")[["revenue", "profit"]].sum().sort_values("revenue").reset_index()
        fig = px.bar(r, y="region", x=["revenue", "profit"], barmode="group", orientation="h", title="Revenue and profit by region",
                     color_discrete_sequence=[BLUE, ORANGE])
        chart(fig, dark)
    a, b = st.columns(2)
    with a:
        p = d.groupby(["product", "category"])[["revenue", "profit"]].sum().reset_index()
        fig = px.scatter(p, x="revenue", y="profit", color="category", hover_name="product", title="Revenue vs profit by product")
        fig.add_hline(y=0, line_dash="dot", line_color=RED)
        chart(fig, dark)
    with b:
        chart(px.area(tot.reset_index(), x="month", y="revenue", title="Monthly sales distribution"), dark)


def product_table(d):
    p = d.groupby(["product", "category"]).agg(units=("quantity", "sum"), revenue=("revenue", "sum"), profit=("profit", "sum")).reset_index()
    p["margin_%"] = (p["profit"] / p["revenue"] * 100).round(1)
    p["status"] = np.where(p["profit"] < 0, "Loss", np.where(p["margin_%"] < p["margin_%"].median(), "Below median", "Strong"))
    return p


def products(d, cur, prev, dark):
    p = product_table(d)
    a, b = st.columns(2)
    with a:
        chart(px.bar(p.nlargest(10, "units").sort_values("units"), x="units", y="product", orientation="h", title="Top 10 by units sold", color_discrete_sequence=["#2563EB"]), dark)
        chart(px.bar(p.nlargest(10, "profit").sort_values("profit"), x="profit", y="product", orientation="h", title="Most profitable", color_discrete_sequence=["#16A34A"]), dark)
    with b:
        chart(px.bar(p.nsmallest(10, "units").sort_values("units", ascending=False), x="units", y="product", orientation="h", title="Bottom 10 by units sold", color_discrete_sequence=["#EA580C"]), dark)
        chart(px.bar(p.groupby("category")["revenue"].sum().reset_index(), x="category", y="revenue", title="Category revenue", color_discrete_sequence=["#9333EA"]), dark)
    st.markdown("#### Product table")
    sort = st.selectbox("Sort by", ["revenue", "profit", "units", "margin_%"])
    st.dataframe(p.sort_values(sort, ascending=False), use_container_width=True, hide_index=True)


def customers(d, cur, prev, dark):
    c = d.groupby("customer").agg(revenue=("revenue", "sum"), orders=("order_id", "nunique")).reset_index()
    first = d.groupby("customer")["date"].min()
    d2 = d.assign(first=d["customer"].map(first))
    new_rev = d2[d2["date"] == d2["first"]]["customer"].nunique()
    k = st.columns(4)
    k[0].metric("Unique customers", f"{len(c):,}")
    k[1].metric("Avg revenue / customer", f"{sym()}{c['revenue'].mean():,.0f}")
    k[2].metric("Repeat customers", f"{(c['orders'] > 1).mean() * 100:.0f}%")
    k[3].metric("Avg orders / customer", f"{c['orders'].mean():.1f}")
    a, b = st.columns(2)
    with a:
        nr = pd.DataFrame({"type": ["Returning", "One-time"], "n": [(c["orders"] > 1).sum(), (c["orders"] == 1).sum()]})
        chart(px.pie(nr, names="type", values="n", hole=.6, title="Returning vs one-time customers", color_discrete_sequence=[BLUE, ORANGE]), dark)
    with b:
        s = d.groupby("segment")["revenue"].sum().reset_index()
        chart(px.pie(s, names="segment", values="revenue", hole=.6, title="Revenue by segment"), dark)
    a, b = st.columns(2)
    with a:
        chart(px.histogram(c, x="orders", title="Purchase frequency (orders per customer)", color_discrete_sequence=[BLUE]), dark)
    with b:
        st.markdown("**Top 10 customers by revenue**")
        st.dataframe(c.nlargest(10, "revenue").reset_index(drop=True), use_container_width=True, hide_index=True)


def regions(d, cur, prev, dark):
    r = d.groupby("region").agg(revenue=("revenue", "sum"), profit=("profit", "sum"), orders=("order_id", "nunique")).reset_index()
    r["share_%"] = (r["revenue"] / r["revenue"].sum() * 100).round(1)
    st.markdown(f'<div style="background:#15803D;color:#FFFFFF;padding:14px 18px;border-radius:10px;font-weight:500;margin-bottom:12px">'
                f'Best: <b>{r.loc[r.revenue.idxmax(), "region"]}</b> &nbsp;|&nbsp; Lowest: <b>{r.loc[r.revenue.idxmin(), "region"]}</b></div>',
                unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        chart(px.bar(r.sort_values("revenue"), x="revenue", y="region", orientation="h", title="Revenue by region", color_discrete_sequence=["#2563EB"]), dark)
        chart(px.bar(r.sort_values("orders"), x="orders", y="region", orientation="h", title="Orders by region", color_discrete_sequence=["#9333EA"]), dark)
    with b:
        chart(px.bar(r.sort_values("profit"), x="profit", y="region", orientation="h", title="Profit by region", color_discrete_sequence=["#EA580C"]), dark)
        chart(px.treemap(r, path=["region"], values="revenue", title="Contribution to revenue", color_discrete_sequence=["#0D9488", "#DB2777", "#B45309", "#4F46E5", "#65A30D", "#0891B2"]), dark)
    st.dataframe(r, use_container_width=True, hide_index=True)


def business(d, cur, prev, dark):
    ins, rec = insights(d)
    st.markdown("#### Insights from your data")
    for i in ins:
        st.markdown(f"<div class='insight'>{i}</div>", unsafe_allow_html=True)
    st.markdown("#### Strategic recommendations")
    for r in rec:
        st.markdown(f"<div class='rec'>{r}</div>", unsafe_allow_html=True)
    num = d[["revenue", "profit", "quantity"]].corr().round(2)
    chart(px.imshow(num, text_auto=True, color_continuous_scale="Blues", title="Correlation matrix"), dark, 300)


@st.cache_resource(show_spinner=False)
def get_db(key, _d):
    return sqlbi.build_db(_d)


def sql_powerbi(d, cur, prev, dark):
    ss = st.session_state
    key = (len(d), round(float(d["revenue"].sum()), 2), str(d["date"].min()), str(d["date"].max()))
    conn = get_db(key, d)
    t1, t2, t3 = st.tabs(["SQL explorer", "Power BI kit", "Schema"])
    with t1:
        st.caption("Queries run on your filtered data, stored as a star schema in an in-memory SQLite database. Read-only.")
        name = st.selectbox("Example query", list(sqlbi.PRESETS))
        q = st.text_area("SQL", sqlbi.PRESETS[name], height=230, key=f"sql_{name}")
        try:
            res = sqlbi.run_sql(conn, q)
        except Exception as e:
            notice("error", f"Query failed: {e}")
            res = None
        if res is not None:
            st.caption(f"{len(res):,} rows")
            st.dataframe(res, use_container_width=True, hide_index=True)
            if 1 < res.shape[1] and pd.api.types.is_numeric_dtype(res.iloc[:, 1]) and 0 < len(res) <= 60:
                chart(px.bar(res, x=res.columns[0], y=res.columns[1], title="Query result"), ss.dark)
            st.download_button("Download result (CSV)", res.to_csv(index=False), "query_result.csv", "text/csv", key="dl_result")
    with t2:
        st.markdown("Everything Power BI Desktop needs to rebuild this dashboard from your data: a star schema as CSV files, "
                    "a SQLite database, example SQL, DAX measures and a theme in your chart colors.")
        st.download_button("Download Power BI kit (.zip)", sqlbi.bundle(d, conn, ss.get("c1", "#2563EB"), ss.get("c2", "#F97316")),
                           "salesiq_powerbi_kit.zip", "application/zip", type="primary", key="dl_kit")
        a, b = st.columns(2)
        a.download_button("DAX measures", sqlbi.DAX, "measures.dax", use_container_width=True, key="dl_dax")
        b.download_button("Power BI theme", sqlbi.theme(ss.get("c1", "#2563EB"), ss.get("c2", "#F97316")), "salesiq_theme.json", use_container_width=True, key="dl_theme")
        st.markdown("**Setup steps**")
        st.markdown(sqlbi.README.split("Steps in Power BI Desktop")[1].split("Using SQL Server")[0])
    with t3:
        for (tname,) in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view') ORDER BY type DESC, name").fetchall():
            n = conn.execute(f'SELECT COUNT(*) FROM "{tname}"').fetchone()[0]
            cols = [r[1] + " " + r[2] for r in conn.execute(f'PRAGMA table_info("{tname}")')]
            st.markdown(f"**{tname}** ({n:,} rows)")
            st.caption(", ".join(cols))
        st.markdown("`fact_sales` joins to `dim_date`, `dim_product`, `dim_customer` and `dim_region` on the matching `*_id` / `date_key` columns.")


def reports(d, cur, prev, dark):
    ins, rec = insights(d)
    md = "# SALESIQ Report\n\n## KPIs\n" + "\n".join(f"- {k}: {fmt(k, v)}" for k, v in cur.items())
    md += "\n\n## Insights\n" + "\n".join(f"- {i}" for i in ins) + "\n\n## Recommendations\n" + "\n".join(f"- {r}" for r in rec)
    st.download_button("Download filtered data (CSV)", d.drop(columns=["month"]).to_csv(index=False), "salesiq_filtered.csv", "text/csv", type="primary", key="dl_filtered")
    st.download_button("Export report (Markdown)", md, "salesiq_report.md", "text/markdown", key="dl_md")
    st.markdown("#### Download charts")
    ss = st.session_state
    ss.figs, ss._collect = {}, True
    ph = st.empty()
    with ph.container():
        for fn in (overview, sales, products, customers, regions, business):
            try:
                fn(d, cur, prev, False)
            except Exception:
                pass
    ph.empty()
    ss._collect = False
    names = sorted(ss.figs)
    if names:
        a, b = st.columns([3, 1])
        name = a.selectbox("Chart", names)
        ext = b.selectbox("Format", ["HTML", "PNG", "SVG"])
        fig = go.Figure(ss.figs[name]).update_layout(paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")
        fname = re.sub(r"\W+", "_", name).strip("_").lower()
        data = None
        if ext == "HTML":
            data, mime = fig.to_html(include_plotlyjs="cdn"), "text/html"
        else:
            try:
                data, mime = fig.to_image(format=ext.lower(), scale=2), f"image/{'png' if ext == 'PNG' else 'svg+xml'}"
            except Exception:
                notice("info", "PNG and SVG export needs the kaleido package (and Chrome on some systems). "
                        "Use HTML, or the camera icon on any chart.")
        if data:
            st.download_button(f"Download {name}", data, f"{fname}.{ext.lower()}", mime, type="primary", key="dl_chart")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for n in names:
                f2 = go.Figure(ss.figs[n]).update_layout(paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")
                z.writestr(re.sub(r"\W+", "_", n).strip("_").lower() + ".html", f2.to_html(include_plotlyjs="cdn"))
        st.download_button("Download all charts (HTML .zip)", buf.getvalue(), "salesiq_charts.zip", "application/zip", key="dl_zip")
    st.markdown("#### Descriptive statistics")
    st.dataframe(d[["revenue", "profit", "quantity"]].describe().round(2), use_container_width=True)
    st.markdown("#### Report preview")
    st.markdown(md)


def settings(df, rep):
    ss = st.session_state
    t1, t2, t3 = st.tabs(["Appearance", "Data tools", "Dataset"])
    with t1:
        a, b = st.columns(2)
        ss.c1 = a.color_picker("Primary chart color", ss.get("c1", "#2563EB"))
        ss.c2 = b.color_picker("Secondary chart color", ss.get("c2", "#F97316"))
        syms = ["$", "€", "£", "₹"]
        ss.cur_sym = a.selectbox("Currency symbol", syms, index=syms.index(ss.get("cur_sym", "$")))
        ss.scale = b.slider("Chart size (%)", 80, 130, ss.get("scale", 100), 5)
        ss.compact = a.toggle("Compact numbers (1.2M)", ss.get("compact", False))
        ss.spark = b.toggle("Show KPI sparklines", ss.get("spark", True))
        st.caption("Dark mode is in the sidebar. Changes apply to every page.")
        with st.expander("Customize individual chart colors"):
            st.caption("Each chart starts with your primary or secondary color. Pick a different one to override just that chart.")
            if st.button("Reset chart colors", key="b_reset_cc"):
                ss.cc = {}
                st.rerun()
            cc, grid = dict(ss.get("cc", {})), st.columns(2)
            for i, (title, roles) in enumerate(CHARTS.items()):
                default = [ss.c1 if r == "p" else ss.c2 if r == "s" else r for r in roles]
                shown = cc.get(title) or default
                with grid[i % 2]:
                    pc = st.columns(len(roles))
                    picked = [pc[j].color_picker(title if len(roles) == 1 else f"{title} (series {j + 1})", shown[j])
                              for j in range(len(roles))]
                if picked != default:
                    cc[title] = picked
                else:
                    cc.pop(title, None)
            ss.cc = cc
        now = (ss.c1, ss.c2, ss.cur_sym, ss.scale, ss.compact, ss.spark, repr(ss.cc))
        if now != ss.get("_applied"):
            ss._applied = now
            st.rerun()
    with t2:
        ss.no_out = st.toggle("Exclude revenue outliers (IQR rule)", ss.get("no_out", False),
                              help="Drops orders far outside the typical revenue range from every page.")
        if ss.no_out != ss.get("_no_out_applied", False):
            ss._no_out_applied = ss.no_out
            st.rerun()
        a, b, c = st.columns(3)
        a.metric("Rows after cleaning", f"{len(df):,}")
        b.metric("Duplicates removed", rep["duplicates"])
        c.metric("Revenue outliers (IQR)", rep["outliers"])
        x, y, z = st.columns(3)
        if x.button("Clear cache", use_container_width=True, key="b_cache"):
            st.cache_data.clear()
            st.toast("Cache cleared", icon="🧹")
        if y.button("Load sample data", use_container_width=True, key="b_sample"):
            ss.raw, ss.flt, ss.override = None, {}, {}
            st.rerun()
        if z.button("Reset all settings", use_container_width=True, key="b_reset_all"):
            for k in ("cc", "c1", "c2", "cur_sym", "scale", "compact", "spark", "no_out", "_applied", "_no_out_applied", "flt", "override"):
                ss.pop(k, None)
            st.rerun()
        st.download_button("Download cleaned data (CSV)", df.drop(columns=["month"]).to_csv(index=False),
                           "salesiq_cleaned.csv", "text/csv", type="primary", key="dl_cleaned")
    with t3:
        raw = ss.raw
        st.caption("Use the Upload data button in the sidebar to load a new file.")
        if raw is not None:
            with st.expander("Map your columns", expanded=bool(ss.get("map_needed"))):
                st.caption("Auto-detection failed or picked the wrong column? Choose the right one. Date and Revenue are required.")
                cols = ["(none)"] + [str(c) for c in raw.columns]
                auto, choice, grid = rep["mapping"], {}, st.columns(2)
                for i, k in enumerate(ALIASES):
                    cur_c = auto.get(k)
                    choice[k] = grid[i % 2].selectbox(k.replace("_", " ").title(), cols,
                                                      index=cols.index(str(cur_c)) if cur_c is not None and str(cur_c) in cols else 0, key=f"map_{k}")
                if st.button("Apply mapping", type="primary", key="b_map"):
                    ss.override = {k: v for k, v in choice.items() if v != "(none)"}
                    st.toast("Mapping applied", icon="✅")
                    st.rerun()
        st.markdown("**Detected column mapping**")
        st.json(rep["mapping"])
        st.markdown("**Columns and types**")
        st.dataframe(pd.DataFrame({"column": df.columns, "type": df.dtypes.astype(str).values,
                                   "missing": df.isna().sum().values}), hide_index=True, use_container_width=True)
        st.markdown("**Preview**")
        st.dataframe(df.head(20), use_container_width=True)

main()