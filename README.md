# Corn Production Pattern Analysis and Forecasting in Agusan del Sur

Interactive decision support dashboard (Streamlit) built on PSA OpenSTAT data.

- Source: PSA OpenSTAT, "Palay and Corn: Volume of Production in Metric Tons" (table 2E4EVCP0)
- Access date: [ADD ACCESS DATE]
- Proponents: [ADD NAMES]
- Scope: Agusan del Sur, total / yellow / white corn, quarterly, 2010-2025

## Folder layout

```
app.py
analysis.py
requirements.txt
data/
  clean_corn_agusan_del_sur_2010_2025.csv   <- cleaned CSV (included)
  raw/2E4EVCP0.xlsx                          <- original PSA download (do not edit)
docs/                                        <- OpenSTAT filter screenshots
```

The CSV needs these columns: `Province, Croptype, Year, Quarter, Production_MT`.

## Run on your computer

```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)

1. Push everything to GitHub (including the CSV in `data/`).
2. Go to share.streamlit.io, sign in with GitHub, click **Create app**.
3. Choose the repo, branch `main`, main file `app.py`, then **Deploy**.
4. If an error appears, open **Manage app** to read the logs.

## Notes

- Forecasts (seasonal naive and Holt-Winters) are planning baselines, not guarantees.
- Flagged anomalies are prompts for review, not proof of a cause.
- Check the Streamlit docs before deploying, since Community Cloud settings can change.
