# Hotel Cancellation Risk Desk
**QM 389 · Using AI for Business Analytics · Individual Project · Eann Gatuna · Purdue University (Fall 2026)**

This app scores every hotel booking's cancellation risk at the moment the booking is made. It ranks bookings by the euros at risk and recommends a deposit, a reminder, or an overbooking action.

- **Approach:** predictive classification with LightGBM gradient boosting, trained on Jul 2015–Dec 2016 arrivals and tested forward in time on Jan–Aug 2017
- **Results on 2017:**
  - ROC-AUC 0.840
  - the riskiest 20% of bookings, ranked by expected loss, hold 58% of cancelled revenue (random targeting: 20%)
  - net revenue protected at the 35% cut-off: €1.29M over 8 months
- **Data:** Antonio, de Almeida & Nunes (2019), *Hotel booking demand datasets*, Data in Brief 22, 41–49 (`hotels.csv`, TidyTuesday mirror)

## Files
| File | Purpose |
|---|---|
| `app.py` | Streamlit app (cleaning pipeline, model, seven tabs incl. AI analyst) |
| `requirements.txt` / `packages.txt` | Python and system dependencies |
| `hotels.csv` | Dataset used |
| `model_results.json` | Results from the analysis notebook (tuning, metrics, drivers, sensitivity tests) |
| `prompt.md` | Final engineered prompts: the build prompt and the in-app AI analyst system prompt |
| `QM389_Hotel_Cancellations_Final.ipynb` | Reproducible analysis notebook |

## Optional: turn on the AI analyst
In Streamlit Cloud, open **Settings → Secrets** and add:
```
GEMINI_API_KEY = "your-gemini-key"
GEMINI_MODEL = "gemini-2.5-flash"
```
Without a key, the analyst uses its built-in, rule-based explanation.

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
