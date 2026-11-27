"""Analysis helpers for the Agusan del Sur corn dashboard.

Only pandas and numpy are needed. Holt-Winters is implemented here (additive
form, parameters chosen by grid search) so deployment does not depend on
statsmodels.
"""
import glob
import os

import numpy as np
import pandas as pd

REQUIRED = ["Province", "Croptype", "Year", "Quarter", "Production_MT"]
CROPS = ["Total Corn", "Yellow Corn", "White Corn"]


# ---------------------------------------------------------------- loading
def find_data_file(base_dir):
    """Find the cleaned corn CSV in data/ or in the main folder."""
    found = []
    for folder in (os.path.join(base_dir, "data"), base_dir):
        for p in sorted(glob.glob(os.path.join(folder, "*.csv"))):
            if "corn" in os.path.basename(p).lower():
                found.append(p)
    found.sort(key=lambda p: ("2010" not in os.path.basename(p), p))
    return found[0] if found else None


def _norm_quarter(x):
    digits = "".join(ch for ch in str(x) if ch.isdigit())
    return int(digits[-1])


def _norm_crop(x):
    s = str(x).lower()
    if "yellow" in s:
        return "Yellow Corn"
    if "white" in s:
        return "White Corn"
    if "total" in s or s.strip() in ("corn", "maize"):
        return "Total Corn"
    return str(x).strip()


def load_data(path):
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(
            "The CSV is missing these columns: %s. Expected: %s"
            % (", ".join(missing), ", ".join(REQUIRED))
        )
    df = df[REQUIRED].copy()
    df["Croptype"] = df["Croptype"].map(_norm_crop)
    df["Quarter"] = df["Quarter"].map(_norm_quarter)
    df["Year"] = df["Year"].astype(int)
    df["Production_MT"] = pd.to_numeric(df["Production_MT"], errors="coerce")
    df["Period"] = df["Year"].astype(str) + " Q" + df["Quarter"].astype(str)
    df["Date"] = pd.to_datetime(
        dict(year=df["Year"], month=df["Quarter"] * 3 - 2, day=1)
    )
    return df.sort_values(["Croptype", "Date"]).reset_index(drop=True)


def data_checks(df):
    """Simple data-quality summary (shown in the Overview tab)."""
    out = {
        "rows": len(df),
        "years": "%d-%d" % (df["Year"].min(), df["Year"].max()),
        "missing_values": int(df["Production_MT"].isna().sum()),
        "duplicate_rows": int(df.duplicated(["Croptype", "Year", "Quarter"]).sum()),
        "series": sorted(df["Croptype"].unique()),
    }
    piv = df.pivot_table(index="Date", columns="Croptype", values="Production_MT")
    if {"Total Corn", "Yellow Corn", "White Corn"} <= set(piv.columns):
        diff = (piv["Total Corn"] - piv["Yellow Corn"] - piv["White Corn"]).abs()
        out["total_equals_sum"] = bool((diff < 0.5).all())
        out["max_total_diff"] = float(diff.max())
    return out


def get_series(df, crop):
    s = df[df["Croptype"] == crop].set_index("Date")["Production_MT"].sort_index()
    return s.astype(float)


# ------------------------------------------------------------ summaries
def annual_table(df):
    t = df.pivot_table(index="Year", columns="Croptype", values="Production_MT", aggfunc="sum")
    return t


def yoy(series_annual):
    return series_annual.pct_change() * 100


def white_share(df):
    a = annual_table(df)
    if "White Corn" in a and "Total Corn" in a:
        return (a["White Corn"] / a["Total Corn"] * 100).rename("White corn share (%)")
    return None


def quarter_share(series):
    """Share of each quarter in its year's total (%)."""
    d = series.to_frame("v")
    d["Year"] = d.index.year
    d["Quarter"] = d.index.quarter
    d["share"] = d["v"] / d.groupby("Year")["v"].transform("sum") * 100
    return d.pivot(index="Year", columns="Quarter", values="share")


# ------------------------------------------------------------- forecasts
def seasonal_naive(train, h):
    m = 4
    vals = train.values
    out = [vals[len(vals) - m + (i % m)] for i in range(h)]
    return np.array(out, dtype=float)


def _hw_run(y, m, a, b, g):
    l = np.mean(y[:m])
    tr = (np.mean(y[m:2 * m]) - np.mean(y[:m])) / m
    s = list(y[:m] - l)
    resid = []
    for t in range(m, len(y)):
        e = y[t] - (l + tr + s[t - m])
        resid.append(e)
        l_new = a * (y[t] - s[t - m]) + (1 - a) * (l + tr)
        tr = b * (l_new - l) + (1 - b) * tr
        s.append(g * (y[t] - l_new) + (1 - g) * s[t - m])
        l = l_new
    return l, tr, s, np.array(resid)


def holt_winters(train, h, m=4, log=False):
    """Additive Holt-Winters. With log=True it is fitted on log1p(values), which
    suits series whose seasonal swings grow with the level (like corn here).
    Returns forecast, approximate 95% band, and the chosen parameters."""
    y = train.values.astype(float)
    if log:
        y = np.log1p(y)
    if len(y) < 2 * m + 2:
        raise ValueError("Not enough data for Holt-Winters.")
    best = None
    for a in (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95):
        for b in (0.0, 0.01, 0.05, 0.1, 0.2):
            for g in (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95):
                l, tr, s, resid = _hw_run(y, m, a, b, g)
                sse = float(np.sum(resid ** 2))
                if best is None or sse < best[0]:
                    best = (sse, a, b, g, l, tr, s, resid)
    _, a, b, g, l, tr, s, resid = best
    n = len(y)
    fc = np.array([l + (i + 1) * tr + s[n - m + (i % m)] for i in range(h)])
    sigma = float(np.std(resid, ddof=1)) if len(resid) > 2 else 0.0
    width = 1.96 * sigma * np.sqrt(np.arange(1, h + 1))
    if log:
        # A band on the log scale becomes unrealistically wide after back-transforming
        # for this series, so no band is reported for the log model.
        return {
            "forecast": np.clip(np.expm1(fc), 0, None),
            "lower": None,
            "upper": None,
            "params": {"alpha": a, "beta": b, "gamma": g},
            "sigma": sigma,
        }
    return {
        "forecast": np.clip(fc, 0, None),
        "lower": np.clip(fc - width, 0, None),
        "upper": fc + width,
        "params": {"alpha": a, "beta": b, "gamma": g},
        "sigma": sigma,
    }


def future_index(last_date, h):
    return pd.date_range(last_date + pd.DateOffset(months=3), periods=h, freq="QS")


def error_metrics(actual, pred, train=None, m=4):
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = actual - pred
    mae = float(np.mean(np.abs(err)))
    out = {"MAE": mae, "RMSE": float(np.sqrt(np.mean(err ** 2)))}
    if train is not None:
        t = np.asarray(train, dtype=float)
        scale = float(np.mean(np.abs(t[m:] - t[:-m])))  # in-sample seasonal naive MAE
        out["MASE"] = mae / scale if scale else float("nan")
    nz = actual != 0
    out["MAPE (%)"] = float(np.mean(np.abs(err[nz] / actual[nz])) * 100) if nz.any() else float("nan")
    return out


MODELS = ["Seasonal naive", "Holt-Winters", "Holt-Winters (log)"]


def _predict(model, train, h):
    if model == "Seasonal naive":
        v = seasonal_naive(train, h)
        return {"forecast": v, "lower": None, "upper": None}
    return holt_winters(train, h, log=(model == "Holt-Winters (log)"))


def backtest(series, test_q=8):
    """Hold out the last test_q quarters and compare all models."""
    train, test = series.iloc[:-test_q], series.iloc[-test_q:]
    preds = {m: _predict(m, train, test_q) for m in MODELS}
    table = pd.DataFrame(
        {m: error_metrics(test.values, preds[m]["forecast"], train.values) for m in MODELS}
    ).T
    detail = pd.DataFrame({"Actual": test.values}, index=test.index)
    for m in MODELS:
        detail[m] = preds[m]["forecast"]
    return {"train": train, "test": test, "metrics": table, "detail": detail}


def rolling_origin(series, first_test_year=2016, h=4):
    """Evaluate 4-quarter-ahead forecasts from many starting points (one per year).

    More stable than a single 8-quarter test set, which can be unrepresentative.
    """
    rows = {m: {"a": [], "p": []} for m in MODELS}
    train_scale = series.values
    for yr in range(first_test_year, series.index.year.max() + 1):
        train = series[series.index.year < yr]
        test = series[series.index.year == yr]
        if len(test) < h or len(train) < 14:
            continue
        for m in MODELS:
            p = _predict(m, train, h)["forecast"]
            rows[m]["a"].extend(test.values[:h])
            rows[m]["p"].extend(p)
    table = pd.DataFrame(
        {m: error_metrics(rows[m]["a"], rows[m]["p"], train_scale) for m in MODELS if rows[m]["a"]}
    ).T
    return table


def forecast_future(series, h=4, model="Holt-Winters"):
    p = _predict(model, series, h)
    idx = future_index(series.index[-1], h)
    out = pd.DataFrame({"Forecast": p["forecast"]}, index=idx)
    if p["lower"] is not None:
        out["Lower"], out["Upper"] = p["lower"], p["upper"]
    return out


# ------------------------------------------------------------- anomalies
def detect_anomalies(series, method="Robust z-score", threshold=3.0, window=5):
    """Flag quarters that are unusual for their season.

    1. Work in log1p(MT) so small and large quarters are comparable.
    2. For each quarter (Q1..Q4), compare with the local typical value: the
       centered median of the same quarter over `window` years.
    3. Score the leftover residual within each quarter (robust z-score or IQR rule).
    """
    logy = np.log1p(series)
    q = series.index.quarter
    local = pd.Series(index=series.index, dtype=float)
    for qq in (1, 2, 3, 4):
        sub = logy[q == qq]
        local[sub.index] = sub.rolling(window, center=True, min_periods=3).median()
    resid = logy - local
    score = pd.Series(index=series.index, dtype=float)
    flag = pd.Series(False, index=series.index)
    for qq in (1, 2, 3, 4):
        r = resid[q == qq]
        if method == "Robust z-score":
            med = r.median()
            scale = 1.4826 * np.median(np.abs(r - med))
            if not scale or np.isnan(scale):
                scale = r.std() or 1.0
            score[r.index] = (r - med) / scale
            flag[r.index] = score[r.index].abs() > threshold
        else:  # IQR rule, threshold = multiplier k
            q1, q3 = r.quantile(0.25), r.quantile(0.75)
            iqr = q3 - q1
            score[r.index] = r
            flag[r.index] = (r < q1 - threshold * iqr) | (r > q3 + threshold * iqr)
    out = pd.DataFrame(
        {
            "Period": [f"{d.year} Q{d.quarter}" for d in series.index],
            "Production_MT": series.values,
            "Typical_for_quarter_MT": np.expm1(local).values,
            "Score": score.values,
            "Flagged": flag.values,
        },
        index=series.index,
    )
    out["Direction"] = np.where(
        out["Production_MT"] < out["Typical_for_quarter_MT"], "Lower than usual", "Higher than usual"
    )
    out.loc[~out["Flagged"], "Direction"] = ""
    return out


# ------------------------------------------------------ decision support
def indicators(series, anomalies, weak_pct=0.5):
    """Rule-based, plain-language indicators for planners (decision support)."""
    notes = []
    annual = series.groupby(series.index.year).sum()
    if len(annual) >= 2:
        last, prev = annual.iloc[-1], annual.iloc[-2]
        chg = (last - prev) / prev * 100 if prev else float("nan")
        notes.append(
            f"Latest year ({annual.index[-1]}) total is {last:,.0f} MT, "
            f"{chg:+.1f}% versus {annual.index[-2]}."
        )
    if len(annual) >= 5:
        recent = annual.iloc[-3:].mean()
        before = annual.iloc[-6:-3].mean() if len(annual) >= 6 else annual.iloc[:-3].mean()
        trend = (recent - before) / before * 100
        notes.append(f"The last 3-year average is {trend:+.1f}% versus the 3 years before it.")
    qmean = series.groupby(series.index.quarter).mean()
    weak = int(qmean.idxmin())
    strong = int(qmean.idxmax())
    notes.append(
        f"Q{weak} is the weakest quarter on average ({qmean[weak]:,.0f} MT); "
        f"Q{strong} is the strongest ({qmean[strong]:,.0f} MT)."
    )
    flagged = anomalies[anomalies["Flagged"]]
    if len(flagged):
        labels = ", ".join(flagged["Period"].tolist())
        notes.append(f"Quarters flagged for review: {labels}. A flag is a prompt to check, not a cause.")
    else:
        notes.append("No quarters were flagged at the current threshold.")
    return notes
