"""Corn Production Pattern Analysis and Forecasting in Agusan del Sur
Interactive decision support dashboard (Streamlit).

Data: PSA OpenSTAT, Palay and Corn: Volume of Production in Metric Tons.
"""
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analysis as an

BASE = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="Agusan del Sur Corn Dashboard", page_icon="🌽", layout="wide")


@st.cache_data
def get_data(path):
    return an.load_data(path)


path = an.find_data_file(BASE)
if path is None:
    st.error(
        "The data file was not found. Upload the cleaned CSV (name must contain 'corn', "
        "for example clean_corn_agusan_del_sur_2010_2025.csv) to the 'data' folder of "
        "your GitHub repository, then reboot the app."
    )
    st.stop()

try:
    df_all = get_data(path)
except Exception as e:  # show a readable message instead of a crash
    st.error(f"The data file could not be read: {e}")
    st.stop()

# ---------------------------------------------------------------- sidebar
st.sidebar.title("Filters")
crop = st.sidebar.selectbox("Corn type", ["Total Corn", "Yellow Corn", "White Corn"])
ymin, ymax = int(df_all["Year"].min()), int(df_all["Year"].max())
yr = st.sidebar.slider("Year range (for charts)", ymin, ymax, (ymin, ymax))
st.sidebar.caption(
    "Forecasting and anomaly detection always use the full series. "
    "The year range only changes what the charts show."
)

df = df_all[(df_all["Year"] >= yr[0]) & (df_all["Year"] <= yr[1])]
series_full = an.get_series(df_all, crop)
series = an.get_series(df, crop)

st.title("Corn Production in Agusan del Sur")
st.caption(
    "Source: PSA OpenSTAT, Palay and Corn: Volume of Production in Metric Tons "
    "(provincial level, quarterly). Findings describe patterns and support planning; "
    "they do not prove causes."
)

tabs = st.tabs(
    [
        "Overview",
        "Trends",
        "Seasonality",
        "Yellow vs White",
        "Anomalies",
        "Forecast",
        "Decision Support",
        "Report & Data",
    ]
)

# --------------------------------------------------------------- Overview
with tabs[0]:
    chk = an.data_checks(df_all)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", chk["rows"])
    c2.metric("Years", chk["years"])
    c3.metric("Missing values", chk["missing_values"])
    c4.metric("Duplicate rows", chk["duplicate_rows"])
    if "total_equals_sum" in chk:
        if chk["total_equals_sum"]:
            st.success("Total Corn equals Yellow + White in every quarter.")
        else:
            st.warning(f"Total Corn differs from Yellow + White (max difference {chk['max_total_diff']:,.2f} MT).")
    annual = an.annual_table(df)
    st.subheader(f"Annual total, {crop} (MT)")
    if crop in annual:
        st.metric(f"Latest year ({annual.index[-1]})", f"{annual[crop].iloc[-1]:,.0f} MT")
    st.subheader("Summary statistics (quarterly MT)")
    if len(series):
        st.dataframe(series.describe().round(1).to_frame("Production_MT"))
        fig = px.histogram(series, nbins=20, labels={"value": "MT per quarter"}, title="Distribution of quarterly production")
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig)

# ----------------------------------------------------------------- Trends
with tabs[1]:
    st.subheader("Quarterly production")
    fig = px.line(series.reset_index(), x="Date", y="Production_MT", markers=True,
                  labels={"Production_MT": "MT", "Date": ""})
    st.plotly_chart(fig)
    ma = series.rolling(4).mean()
    st.subheader("4-quarter moving average")
    fig = px.line(ma.dropna().reset_index(), x="Date", y="Production_MT", labels={"Production_MT": "MT", "Date": ""})
    st.plotly_chart(fig)
    st.subheader("Annual total and year-on-year change")
    ann = series.groupby(series.index.year).sum()
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.bar(ann.reset_index(), x="Date", y="Production_MT", labels={"Date": "Year", "Production_MT": "MT"}))
    y = an.yoy(ann).dropna()
    c2.plotly_chart(px.bar(y.reset_index(), x="Date", y="Production_MT", labels={"Date": "Year", "Production_MT": "% change"}))

# ------------------------------------------------------------ Seasonality
with tabs[2]:
    st.subheader("Production by year and quarter (MT)")
    piv = series.to_frame("v")
    piv["Year"], piv["Quarter"] = piv.index.year, "Q" + piv.index.quarter.astype(str)
    piv = piv.pivot(index="Year", columns="Quarter", values="v")
    st.plotly_chart(px.imshow(piv, text_auto=".0f", aspect="auto", color_continuous_scale="YlGn"))
    st.subheader("Each quarter's share of the year's total (%)")
    qs = an.quarter_share(series)
    qs.columns = ["Q" + str(c) for c in qs.columns]
    st.plotly_chart(px.imshow(qs, text_auto=".1f", aspect="auto", color_continuous_scale="Blues"))
    st.caption("Years with missing quarters in the selected range will show gaps.")

# --------------------------------------------------------- Yellow vs White
with tabs[3]:
    st.subheader("Yellow and white corn")
    sub = df[df["Croptype"].isin(["Yellow Corn", "White Corn"])]
    ann2 = sub.pivot_table(index="Year", columns="Croptype", values="Production_MT", aggfunc="sum")
    st.plotly_chart(px.bar(ann2.reset_index(), x="Year", y=[c for c in ann2.columns], barmode="stack",
                           labels={"value": "MT", "variable": "Corn type"}))
    sh = an.white_share(df)
    if sh is not None:
        st.subheader("White corn share of total (%)")
        st.plotly_chart(px.line(sh.reset_index(), x="Year", y=sh.name, markers=True))
        st.caption("A falling share means yellow corn makes up more of provincial output. "
                   "This describes a pattern; it does not explain why.")

# -------------------------------------------------------------- Anomalies
with tabs[4]:
    st.subheader(f"Unusual quarters: {crop}")
    st.write(
        "Seasonality is removed first (each quarter is compared with the typical value for "
        "that quarter), then unusual leftovers are flagged. A flag is a prompt for the "
        "office to review, not proof of a cause."
    )
    method = st.radio("Method", ["Robust z-score", "IQR rule"], horizontal=True)
    if method == "Robust z-score":
        thr = st.slider("Threshold (absolute score)", 2.0, 5.0, 3.0, 0.5)
    else:
        thr = st.slider("IQR multiplier", 1.0, 3.0, 1.5, 0.5)
    an_df = an.detect_anomalies(series_full, method, thr)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=an_df.index, y=an_df["Production_MT"], mode="lines+markers", name="Actual"))
    fl = an_df[an_df["Flagged"]]
    fig.add_trace(go.Scatter(x=fl.index, y=fl["Production_MT"], mode="markers", name="Flagged",
                             marker=dict(size=14, color="red", symbol="x")))
    fig.update_layout(yaxis_title="MT", xaxis_title="")
    st.plotly_chart(fig)
    st.write(f"{len(fl)} of {len(an_df)} quarters flagged. Try several thresholds, since the result depends on the setting.")
    if len(fl):
        st.dataframe(fl[["Period", "Production_MT", "Typical_for_quarter_MT", "Score", "Direction"]].round(1).reset_index(drop=True))

# --------------------------------------------------------------- Forecast
with tabs[5]:
    st.subheader(f"Forecast: {crop}")
    st.write(
        "Two methods are compared: **seasonal naive** (same quarter last year) and "
        "**Holt-Winters** (additive exponential smoothing, also on a log scale). The last quarters are held out "
        "as a test set. Forecasts are planning baselines, not guarantees."
    )
    c1, c2 = st.columns(2)
    test_q = c1.slider("Test set size (quarters)", 4, 12, 8, 4)
    horizon = c2.slider("Forecast horizon (quarters)", 4, 8, 4, 4)
    try:
        bt = an.backtest(series_full, test_q)
        st.markdown("**Test-set error (lower is better)**")
        st.dataframe(bt["metrics"].round(2))
        st.caption("MASE below 1 means the model beats a naive in-sample seasonal forecast.")
        d = bt["detail"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=bt["train"].index, y=bt["train"].values, name="Training data"))
        fig.add_trace(go.Scatter(x=d.index, y=d["Actual"], name="Actual (test)"))
        for m, dash in zip(an.MODELS, ["dot", "dash", "dashdot"]):
            fig.add_trace(go.Scatter(x=d.index, y=d[m], name=m, line=dict(dash=dash)))
        fig.update_layout(title="Backtest", yaxis_title="MT", xaxis_title="")
        st.plotly_chart(fig)

        st.markdown("**Rolling-origin check (4-quarter-ahead forecasts, one start per year from 2016)**")
        ro = an.rolling_origin(series_full)
        st.dataframe(ro.round(2))
        st.caption("A single test set can be unrepresentative, so this repeats the test from many "
                   "starting points. Compare it with the table above.")
        best = ro["MAE"].idxmin()
        st.info(f"Lowest MAE in the rolling-origin check: {best}. If models are close, the simpler "
                "method is just as useful for planning.")

        st.markdown("**Forecast beyond the data**")
        model = st.selectbox("Model for the forecast", an.MODELS, index=an.MODELS.index(best))
        fut = an.forecast_future(series_full, horizon, model)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=series_full.index, y=series_full.values, name="History"))
        if "Upper" in fut:
            fig.add_trace(go.Scatter(x=fut.index, y=fut["Upper"], line=dict(width=0), showlegend=False))
            fig.add_trace(go.Scatter(x=fut.index, y=fut["Lower"], fill="tonexty", line=dict(width=0),
                                     name="Approx. 95% range"))
        fig.add_trace(go.Scatter(x=fut.index, y=fut["Forecast"], name=model, mode="lines+markers"))
        fig.update_layout(yaxis_title="MT", xaxis_title="")
        st.plotly_chart(fig)
        out = fut.copy()
        out.index = [f"{d.year} Q{d.quarter}" for d in out.index]
        st.dataframe(out.round(0))
        st.caption("Ranges (only shown for additive Holt-Winters) are approximate. Forecasts cannot "
                   "anticipate typhoons, drought, pests, or other sudden events.")
    except Exception as e:
        st.warning(f"The forecast could not be computed: {e}")

# -------------------------------------------------------- Decision Support
with tabs[6]:
    st.subheader("Priority indicators")
    st.write("Plain-language indicators for planners. These support decisions; they do not make them.")
    for crop_name in ["Total Corn", "Yellow Corn", "White Corn"]:
        s_full = an.get_series(df_all, crop_name)
        a_df = an.detect_anomalies(s_full, "Robust z-score", 3.0)
        with st.expander(crop_name, expanded=(crop_name == crop)):
            for n in an.indicators(s_full, a_df):
                st.write("- " + n)
    st.caption("Thresholds here are examples. In the actual study they should be set with the agriculture office.")

# ---------------------------------------------------------- Report & Data
with tabs[7]:
    st.subheader("Downloads")
    s_full = series_full
    a_df = an.detect_anomalies(s_full, "Robust z-score", 3.0)
    lines = [
        f"# Corn production summary: Agusan del Sur ({crop})",
        "",
        "Source: PSA OpenSTAT, Palay and Corn: Volume of Production in Metric Tons (provincial, quarterly).",
        f"Coverage: {ymin}-{ymax}. Rows in file: {len(df_all)}.",
        "",
        "## Indicators",
    ] + ["- " + n for n in an.indicators(s_full, a_df)] + [
        "",
        "## Notes",
        "- Provincial-level data only; production volume only.",
        "- Forecasts are planning baselines, not guarantees.",
        "- Flagged quarters are prompts for review, not proof of a cause.",
    ]
    report = "\n".join(lines)
    st.download_button("Download summary report (.md)", report, file_name="corn_summary.md")
    st.download_button("Download cleaned data (.csv)",
                       df_all.drop(columns=["Date"]).to_csv(index=False),
                       file_name="clean_corn_agusan_del_sur.csv")
    st.subheader("Data table")
    st.dataframe(df.drop(columns=["Date"]))
    st.subheader("Source and limitations")
    st.markdown(
        "- Source: PSA OpenSTAT. Add the table name and **access date** here.\n"
        "- Recent values may be preliminary and revised by PSA.\n"
        "- Provincial level only, so no municipal patterns.\n"
        "- Only production volume is used (no area, yield, price, or weather).\n"
        "- Patterns are not proof of causes."
    )
