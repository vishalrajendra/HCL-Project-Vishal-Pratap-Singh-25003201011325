"""Schema-agnostic profiling and insights: builds dashboards from whatever columns a file has."""
import calendar
import re
import warnings

import numpy as np
import pandas as pd

MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_name) if m}
ABBR = {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m}
HINTS = ("date", "month", "period", "time", "day", "week", "year", "quarter")


def month_of(x):
    if x in MONTHS:
        return MONTHS[x]
    if x.isalpha() and len(x) <= 9 and x[:3] in ABBR:
        return ABBR[x[:3]]
    return None


def as_numeric(s):
    """Return a numeric version of s if it is (mostly) numeric text, else None."""
    t = s.astype(str).str.replace(r"[,$₹€£%\s]", "", regex=True)
    n = pd.to_numeric(t, errors="coerce")
    ok = s.notna().sum()
    return n if ok and n.notna().sum() / ok >= .9 else None


def find_time(df):
    """Best date/month/year-like column -> (column, kind, key Series, label Series)."""
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            k = df[c].dt.to_period("M").dt.to_timestamp()
            return c, "date", k, k.dt.strftime("%b %Y")
    for c in df.columns:
        s, hinted = df[c], any(h in str(c).lower() for h in HINTS)
        if pd.api.types.is_numeric_dtype(s):
            if hinted and s.notna().all():
                return c, "number", s, s.astype(str)
            continue
        v = s.astype(str).str.strip().str.lower()
        m = v.map(month_of)
        if m.notna().mean() >= .9:
            return c, "month", m, v.str.title()
        if hinted:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dt = pd.to_datetime(s, errors="coerce", format="mixed")
            if dt.notna().mean() >= .9:
                k = dt.dt.to_period("M").dt.to_timestamp()
                return c, "date", k, k.dt.strftime("%b %Y")
    return None, None, None, None


def profile(raw):
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.drop_duplicates().reset_index(drop=True)
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c]):
            n = as_numeric(df[c])
            if n is not None:
                df[c] = n
    tcol, kind, key, label = find_time(df)
    if tcol is None:
        key, label = pd.Series(np.arange(len(df)), index=df.index), pd.Series(np.arange(1, len(df) + 1).astype(str), index=df.index)
    df["_key"], df["_label"] = key, label
    nums = [c for c in df.columns if c not in ("_key", "_label", tcol) and pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c])]
    cats = [c for c in df.columns if c not in nums and c not in ("_key", "_label", tcol)
            and not pd.api.types.is_datetime64_any_dtype(df[c]) and df[c].nunique() <= 30]
    totals = [c for c in nums if re.match(r"(?i)^(total|sum|grand|overall)", c)]
    parts = [c for c in nums if c not in totals] or nums
    return dict(df=df, tcol=tcol, kind=kind, nums=nums, cats=cats, totals=totals, parts=parts)


def series(P, cols):
    return P["df"].groupby(["_key", "_label"], sort=True)[cols].sum().reset_index().sort_values("_key")


def num(v):
    a = abs(v)
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if a >= div:
            return f"{v / div:.1f}{suf}"
    return f"{v:,.2f}" if a < 100 and v != int(v) else f"{v:,.0f}"


def insights(P):
    df, nums, cats, parts, totals, tcol = (P[k] for k in ("df", "nums", "cats", "parts", "totals", "tcol"))
    ins, rec = [], []
    ins.append(f"The file has **{len(df):,} rows**, **{len(nums)} numeric** and **{len(cats)} category** columns; "
               + (f"the time axis is **{tcol}**." if tcol else "no date or month column was found, so rows follow file order."))
    miss = df[nums + cats].isna().sum()
    miss = miss[miss > 0]
    if len(miss):
        ins.append("Missing values: " + ", ".join(f"{c} ({n})" for c, n in miss.items()) + ".")
        rec.append("Fill or remove the missing values listed above before relying on those columns.")
    for c in (totals or nums)[:3]:
        s = series(P, [c]).set_index("_label")[c]
        if len(s) > 1:
            first, last = s.iloc[0], s.iloc[-1]
            chg = f"; first to last period change {((last - first) / abs(first) * 100):+.1f}%" if first else ""
            ins.append(f"**{c}** peaks in **{s.idxmax()}** ({num(s.max())}) and is lowest in **{s.idxmin()}** ({num(s.min())}){chg}.")
            rec.append(f"Look into why {c} is weakest in {s.idxmin()} and what drove {s.idxmax()}.")
    if len(parts) > 1:
        t = df[parts].sum()
        sh = t / t.sum() * 100
        ins.append(f"Among {len(parts)} columns, **{t.idxmax()}** is largest ({sh.max():.1f}% of their combined total) and **{t.idxmin()}** smallest ({sh.min():.1f}%).")
        rec.append(f"{t.idxmax()} carries the most weight; {t.idxmin()} is the one to review or grow.")
    if len(nums) > 1:
        cm = df[nums].corr().abs().where(~np.eye(len(nums), dtype=bool))
        if cm.notna().any().any():
            a, b = cm.stack().idxmax()
            r = df[nums].corr().loc[a, b]
            ins.append(f"Strongest relationship: **{a}** and **{b}** (correlation {r:.2f}).")
    out = {}
    for c in nums:
        q1, q3 = df[c].quantile([.25, .75])
        n = int(((df[c] < q1 - 1.5 * (q3 - q1)) | (df[c] > q3 + 1.5 * (q3 - q1))).sum())
        if n:
            out[c] = n
    if out:
        ins.append("Unusual values (IQR rule): " + ", ".join(f"{c} ({n})" for c, n in list(out.items())[:5]) + ".")
    return ins, rec