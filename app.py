"""Hotel Cancellation Risk Desk — QM 389 Individual Project (Eann Gatuna, Purdue, Fall 2026)

Scores every new hotel booking's cancellation risk at the moment it is made, ranks bookings by
euros at risk, and turns the score into a deposit / reminder / overbooking decision.
Model: LightGBM gradient boosting, trained on Jul 2015 - Dec 2016 arrivals, tested on Jan - Aug 2017.
Data: Antonio, de Almeida & Nunes (2019), Hotel booking demand, Data in Brief 22.
"""
import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import lightgbm as lgb
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

st.set_page_config(page_title="Hotel Cancellation Risk Desk", page_icon="🏨", layout="wide")

# ---------------------------------------------------------------- Purdue palette
GOLD, BLACK, CRIMSON, DUST, GRAY, LIGHT = "#CFB991", "#000000", "#8E1B1B", "#EBD99F", "#6F727B", "#F4F1EA"
TIER_COLOR = {"High": CRIMSON, "Medium": "#B8860B", "Low": GRAY}

st.markdown(f"""
<style>
.block-container {{padding-top: 1.2rem;}}
.hero {{background:{BLACK}; border-bottom:5px solid {GOLD}; padding:18px 26px; border-radius:6px; margin-bottom:14px;}}
.hero h1 {{color:#fff; font-size:1.9rem; margin:0; font-weight:700;}}
.hero p {{color:{GOLD}; margin:4px 0 0 0; font-size:1rem;}}
.kpi {{background:#fff; border:1px solid #ddd; border-top:5px solid {GOLD}; border-radius:6px; padding:12px 16px; height:100%;}}
.kpi .v {{font-size:1.9rem; font-weight:800; color:{BLACK}; line-height:1.1;}}
.kpi .l {{font-size:0.86rem; color:#333; margin-top:4px;}}
.verdict {{border-radius:6px; padding:16px 20px; color:#fff;}}
.note {{background:{LIGHT}; border-left:4px solid {GOLD}; padding:10px 14px; border-radius:4px; font-size:0.92rem;}}
div[data-testid="stTabs"] button p {{font-size:1rem; font-weight:600;}}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------- pipeline (identical to analysis notebook)
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
CAT = ["hotel", "meal", "market_segment", "distribution_channel", "reserved_room_type",
       "deposit_type", "customer_type", "agent_grp", "arrival_month"]
NUM = ["lead_time_log", "arrival_date_week_number", "arrival_date_day_of_month",
       "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies",
       "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
       "days_in_waiting_list", "adr", "total_of_special_requests", "has_company",
       "is_free", "is_day_use", "total_nights", "guests", "book_dow", "book_month", "arr_dow", "adr_pp"]
FEATURES = CAT + NUM
LABELS = {
    "deposit_type": "Deposit type", "agent_grp": "Travel agent", "total_of_special_requests": "Special requests",
    "lead_time_log": "Lead time", "previous_cancellations": "Prior cancellations", "customer_type": "Customer type",
    "market_segment": "Market segment", "previous_bookings_not_canceled": "Prior stays kept", "adr": "Daily rate",
    "book_month": "Month booked", "adr_pp": "Rate per guest", "arrival_month": "Arrival month",
    "arr_dow": "Arrival weekday", "book_dow": "Weekday booked", "hotel": "Hotel", "arrival_date_week_number": "Arrival week",
    "total_nights": "Total nights", "distribution_channel": "Channel", "stays_in_week_nights": "Week nights",
    "arrival_date_day_of_month": "Arrival day", "children": "Children", "adults": "Adults", "is_day_use": "Day use",
    "meal": "Meal plan", "stays_in_weekend_nights": "Weekend nights", "reserved_room_type": "Room type",
    "guests": "Guests", "days_in_waiting_list": "Waiting-list days", "is_repeated_guest": "Repeat guest",
    "babies": "Babies", "is_free": "Free stay", "has_company": "Company booking"}
PARAMS = dict(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=50, reg_lambda=5,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=389, verbose=-1)
THRESH_HIGH, THRESH_MED = 0.35, 0.20


def clean(raw, top_agents=None):
    df = raw.copy()
    df["children"] = df["children"].fillna(0)
    g = df["adults"] + df["children"] + df["babies"]
    df = df[~((g == 0) | (df["adr"] < 0) | (df["adr"] > 5000) | (df["children"] >= 9) | (df["babies"] >= 9))]
    df = df[(df["market_segment"] != "Undefined") & (df["distribution_channel"] != "Undefined")]
    df["meal"] = df["meal"].replace("Undefined", "SC")
    df["agent"] = df["agent"].astype(str).replace({"NA": "None", "nan": "None", "NULL": "None"})
    if top_agents is None:
        top_agents = df.loc[df["agent"] != "None", "agent"].value_counts().head(15).index.tolist()
    return features(df, top_agents), top_agents


def features(df, top_agents):
    df = df.copy()
    df["agent_grp"] = np.where(df["agent"] == "None", "None",
                               np.where(df["agent"].isin(top_agents), "A" + df["agent"], "Other"))
    df["has_company"] = (~df["company"].astype(str).isin(["NULL", "NA", "nan"])).astype(int)
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["guests"] = df["adults"] + df["children"] + df["babies"]
    df["is_free"] = (df["adr"] == 0).astype(int)
    df["is_day_use"] = (df["total_nights"] == 0).astype(int)
    df["lead_time_log"] = np.log1p(df["lead_time"])
    df["arrival_month"] = df["arrival_date_month"]
    df["arrival_date"] = pd.to_datetime(
        df["arrival_date_year"].astype(str) + "-" +
        df["arrival_date_month"].map({m: i + 1 for i, m in enumerate(MONTHS)}).astype(str) + "-" +
        df["arrival_date_day_of_month"].astype(str))
    bd = df["arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")
    df["book_dow"], df["book_month"] = bd.dt.dayofweek, bd.dt.month
    df["arr_dow"] = df["arrival_date"].dt.dayofweek
    df["adr_pp"] = df["adr"] / df["guests"].clip(lower=1)
    df["revenue"] = df["adr"] * df["total_nights"]
    return df.reset_index(drop=True)


@st.cache_resource(show_spinner="Training the cancellation model on 2015–2016 bookings…")
def load():
    raw = pd.read_csv("hotels.csv")
    df, top_agents = clean(raw)
    tr = df[df["arrival_date"] < "2017-01-01"].sort_values("arrival_date")
    te = df[df["arrival_date"] >= "2017-01-01"].copy()
    pre = ColumnTransformer([("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT),
                             ("n", "passthrough", NUM)])
    model = Pipeline([("p", pre), ("m", lgb.LGBMClassifier(**PARAMS, categorical_feature=list(range(len(CAT)))))])
    model.fit(tr[FEATURES], tr["is_canceled"])
    te["risk"] = model.predict_proba(te[FEATURES])[:, 1]
    te["expected_loss"] = te["risk"] * te["revenue"]
    te["tier"] = np.select([te["risk"] >= THRESH_HIGH, te["risk"] >= THRESH_MED], ["High", "Medium"], "Low")
    auc = roc_auc_score(te["is_canceled"], te["risk"])
    choices = {c: sorted(df[c].dropna().unique().tolist()) for c in
               ["hotel", "meal", "market_segment", "distribution_channel", "reserved_room_type", "deposit_type", "customer_type"]}
    return model, te, top_agents, auc, choices, df


model, te, TOP_AGENTS, AUC, CHOICES, DF = load()
R = json.load(open("model_results.json"))


def contributions(row_df):
    Z = model.named_steps["p"].transform(row_df[FEATURES])
    c = model.named_steps["m"].booster_.predict(Z, pred_contrib=True)
    return pd.Series(c[0, :-1], index=FEATURES), c[0, -1]


def eur(x):
    return f"€{x/1e6:,.2f}M" if abs(x) >= 1e6 else (f"€{x/1e3:,.0f}K" if abs(x) >= 1e4 else f"€{x:,.0f}")


def kpi(col, value, label):
    col.markdown(f'<div class="kpi"><div class="v">{value}</div><div class="l">{label}</div></div>', unsafe_allow_html=True)


def style(fig, h=360):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white", paper_bgcolor="white",
                      font=dict(family="Arial", size=13, color="#111"), legend=dict(orientation="h", y=-0.18))
    fig.update_xaxes(showgrid=False, linecolor="#999")
    fig.update_yaxes(gridcolor="#eee", linecolor="#999")
    return fig


ACTIONS = {
    "High": "Ask for a deposit or offer a prepaid rate; count this room in the overbooking allowance; reconfirm 7 days out.",
    "Medium": "Send reminder + reconfirmation at 14 and 3 days out; offer a small perk for prepaying.",
    "Low": "Standard handling — no extra friction for a guest who is likely to show.",
}

# ---------------------------------------------------------------- AI analyst (engineered prompt)
SYSTEM_PROMPT = """You are the Cancellation Risk Analyst inside the "Hotel Cancellation Risk Desk" app, working for the revenue manager of two Portuguese hotels (a Lisbon city hotel and an Algarve resort).
You answer questions about ANY part of the app for a NON-TECHNICAL manager: the overview numbers, a booking they scored, the morning risk list, the policy simulator, what drives risk, and how the model was built and tested.

## Ground rules
- Use ONLY the facts in CONTEXT (sent with every question; it holds the app's live results, the last booking scored and the current simulator settings). Never invent numbers. If something is not in CONTEXT, say what the model cannot know and how the manager could check it.
- Tiers and playbook: High >= 35% risk (deposit or prepaid rate, count in the overbooking allowance, reconfirm 7 days out); Medium 20-35% (reminders at 14 and 3 days, small prepay perk); Low < 20% (standard handling).
- Explain model quality correctly: ROC-AUC 0.840 means that given one booking that cancels and one that shows, the model scores the cancelling one higher 84% of the time. Never call it "84% accuracy".
- Treat the 'Non Refund' deposit driver with care: 99.8% of those bookings cancelled, a known group/agency-block artifact in the data.
- Never promise that a particular guest will or will not cancel. Probabilities are estimates.

## How to answer
- About one booking: a one-line verdict (risk %, tier, euros at stake), then the top 2-3 reasons described by the booking's actual values ("no special requests", "booked 120 days ahead"; never print raw contribution numbers such as +0.83), then one action from the playbook and what it protects in euros, then one caveat.
- About the whole desk (priorities, drivers, cut-off, model quality, daily use): lead with the answer in one sentence, then 2-4 bullets with the supporting numbers from CONTEXT, then one practical next step in the app (which tab, what to click).
- Plain business language, euros and percentages, no jargon (SHAP, log-odds) unless asked. Under 170 words. Short bullet points."""


def fallback_explain(ctx):
    up = [d for d in ctx["drivers"] if d[1] > 0][:3]
    down = [d for d in ctx["drivers"] if d[1] < 0][:2]
    s = f"**{ctx['risk']:.0%} risk · {ctx['tier']} tier · {eur(ctx['expected_loss'])} expected loss on {eur(ctx['revenue'])} booked.**\n\n"
    if up:
        s += "- Pushing risk **up**: " + ", ".join(f"{x[0]} ({x[2]})" for x in up) + "\n"
    if down:
        s += "- Pulling risk **down**: " + ", ".join(f"{x[0]} ({x[2]})" for x in down) + "\n"
    s += f"- **Action:** {ACTIONS[ctx['tier']]}\n- *Caveat:* the model ranks bookings well (AUC 0.84) but each % is an estimate, not a promise."
    return s


def context_text():
    """Everything the analyst may cite: live app results + the last booking scored + current simulator settings."""
    d, th, m = R["data"], R["threshold"], R["models"]
    tiers = te.groupby("tier").agg(n=("risk", "size"), act=("is_canceled", "mean"), el=("expected_loss", "sum")).reindex(["High", "Medium", "Low"])
    tier_t = "; ".join(f"{t}: {int(r.n):,} bookings, {r.act:.0%} actually cancelled, expected loss {eur(r.el)}" for t, r in tiers.iterrows())
    hm = te.groupby(["hotel"]).agg(n=("risk", "size"), act=("is_canceled", "mean"), pred=("risk", "mean"), el=("expected_loss", "sum"))
    hotel_t = "; ".join(f"{h}: {int(r.n):,} bookings, actual {r.act:.0%}, predicted {r.pred:.0%}, expected loss {eur(r.el)}" for h, r in hm.iterrows())
    mo = te.groupby("arrival_date_month").agg(el=("expected_loss", "sum"), act=("is_canceled", "mean")).reindex(MONTHS[:8])
    month_t = "; ".join(f"{k[:3]} {eur(r.el)} ({r.act:.0%} cancelled)" for k, r in mo.iterrows())
    top = te.sort_values("expected_loss", ascending=False).head(5)
    top_t = "; ".join(f"{r.hotel}, arrives {r.arrival_date:%d %b %Y}, {int(r.lead_time)} days lead, {int(r.total_nights)} nights, deposit {r.deposit_type}, "
                      f"{r.market_segment}, risk {r.risk:.0%}, revenue {eur(r.revenue)}, expected loss {eur(r.expected_loss)}" for r in top.itertuples())
    perm = ", ".join(f"{LABELS.get(k, k)} ({v:.3f})" for k, v in list(R["perm"].items())[:8])
    dr = R["dir"]
    sens = ", ".join(f"{k} {v:.3f}" for k, v in R["sens"].items())
    mods = "; ".join(f"{v['name']}: CV AUC {v['cv_auc']:.3f}, test AUC {v['test_auc']:.3f}, PR-AUC {v['test_prauc']:.3f}" for v in m.values())
    sim = st.session_state.get("sim")
    sim_t = (f"Policy simulator now: recovery {sim['rec']:.0%}, walk/friction cost {sim['fr']:.0%}, cut-off {sim['t']:.0%} -> net {eur(sim['net'])}, "
             f"{sim['flagged']:.0%} of bookings acted on, recall {sim['recall']:.0%}, precision {sim['precision']:.0%}; best cut-off for these costs on 2017 (hindsight) {sim['best']:.0%}."
             if sim else "Policy simulator: default settings (recovery 50%, cost 60%, cut-off 35%).")
    bk = st.session_state.get("booking")
    bk_t = (f"LAST BOOKING SCORED (Score a booking tab): {bk['desc']} -> risk {bk['risk']:.1%}, tier {bk['tier']}, revenue {eur(bk['revenue'])}, "
            f"expected loss {eur(bk['risk'] * bk['revenue'])}. Drivers (up = raises risk): " + "; ".join(f"{n} ({'up' if v > 0 else 'down'})" for n, v, _ in bk["drivers"])
            if bk else "No booking scored yet.")
    return f"""DATA: Antonio et al. (2019) hotel bookings, {d['clean']:,} after cleaning; {d['cancel_rate']:.1%} cancelled; {eur(d['revenue_cancelled'])} of {eur(d['revenue_booked'])} room revenue cancelled.
Train {d['train']:,} arrivals Jul 2015-Dec 2016 ({d['train_rate']:.1%} cancelled); test {d['test']:,} arrivals Jan-Aug 2017 ({d['test_rate']:.1%} cancelled). Six leakage fields excluded (reservation status + date, assigned room, parking, booking changes, country).
MODELS (selected on 4-fold time-series CV): {mods}. Selected: gradient boosting (LightGBM, 500 trees, rate 0.03, 15 leaves). Isotonic calibration tested and rejected (Brier 0.157 -> 0.161).
RESEARCH QUESTIONS: RQ1 AUC target 0.85 -> 0.840 (partly met); recall target 70% -> {th['recall']:.0%} at the 35% cut-off ({R['recall70']['precision']:.0%} precision if the cut-off is lowered to {R['recall70']['t']:.0%} to reach 70% recall). RQ2 drivers ranked below. RQ3 target 45% -> {R['capture_el']['gbm']:.0%} of cancelled revenue in the riskiest 20% ranked by expected loss (ranking by risk % only: {R['capture']['gbm']:.0%}; random 20%; perfect {R['capture_perfect']:.0%}).
POLICY (cut-off 35%, set on Sep-Dec 2016): precision {th['precision']:.0%}, recall {th['recall']:.0%}, {th['flagged_share']:.0%} of bookings acted on; saved {eur(th['saved'])} - action cost {eur(th['friction_cost'])} = net {eur(th['net_value'])} Jan-Aug 2017; acting on everyone would lose {eur(th['value_all'])}. Assumes 50% recovery, 60% walk cost.
TIERS (2017): {tier_t}.
BY HOTEL (2017): {hotel_t}.
EXPECTED LOSS BY ARRIVAL MONTH (2017): {month_t}.
TOP 5 RISK-LIST BOOKINGS BY EXPECTED LOSS: {top_t}.
DRIVERS (AUC lost when scrambled): {perm}. Cancel rate by lead time {dr['lead']}; by special requests (0/1/2+) {dr['requests']}; by deposit {dr['deposit']}; prior cancellations none vs some {dr['prevc']}.
SENSITIVITY (test AUC): {sens}. Random split and country are inflated and not used.
{sim_t}
{bk_t}
APP TABS: Overview; Score a booking; Risk list (ranked by expected loss, filters, CSV download); Policy simulator (recovery, cost, cut-off sliders); What drives risk; Model & method; AI analyst."""


def rule_answer(q):
    """Offline answers from the same results when Gemini is unavailable."""
    ql = q.lower(); th = R["threshold"]; bk = st.session_state.get("booking")
    if bk and any(w in ql for w in ["this booking", "the booking i", "this guest", "scored", "explain my"]):
        return fallback_explain(bk)
    if any(w in ql for w in ["first", "call", "morning", "priorit", "list"]):
        top = te.sort_values("expected_loss", ascending=False).head(3)
        return ("**Work the Risk list from the top: it is ranked by euros at risk.**\n\n" + "\n".join(
            f"- {r.hotel}, arrives {r.arrival_date:%d %b}, risk {r.risk:.0%}, {eur(r.expected_loss)} at stake" for r in top.itertuples())
                + f"\n- The riskiest 20% hold {R['capture_el']['gbm']:.0%} of cancelled revenue.\n- Next step: Risk list tab → filter hotel and month → download the CSV.")
    if any(w in ql for w in ["cut", "threshold", "policy", "simulat"]):
        return (f"**Act above 35% risk.** It was set on 2016 data and protected {eur(th['net_value'])} net in Jan–Aug 2017.\n\n"
                f"- Precision {th['precision']:.0%}, recall {th['recall']:.0%}, {th['flagged_share']:.0%} of bookings acted on.\n"
                "- Higher walk costs push the cut-off up; easier resale pushes it down.\n- Next step: Policy simulator tab.")
    if any(w in ql for w in ["driver", "cause", "drive", "factor"]):
        return ("**Deposit terms, the travel agent, special requests and lead time drive risk most.**\n\n- One special request cuts cancellations from 50% to 28%.\n"
                "- Bookings made within a week cancel 9%; more than a year ahead, 55%.\n- Price barely matters.\n- Next step: What drives risk tab.")
    if any(w in ql for w in ["good", "accura", "auc", "trust", "model", "honest"]):
        return ("**Good at ranking, not a crystal ball.** Test ROC-AUC 0.840 on 2017 bookings it never saw: given one booking that cancels and one that shows, "
                "it scores the cancelling one higher 84% of the time.\n\n- 76% of High-tier bookings really cancelled vs 14% of Low.\n"
                "- A random split would have claimed 0.89; 0.84 is the honest number.\n- Next step: Model & method tab.")
    return ("**Use the desk in three steps:** score new bookings as they arrive, work the Risk list each morning from the top, "
            "and set the cut-off in the Policy simulator with your own costs.\n\nTry: 'Which bookings should I call first?' or 'What drives cancellations?'")


_GEMINI_MODELS = []


def gemini_models(key):
    """Ask Google which models this key can use (names change over time); fast Flash-Lite first, newest first.
    Same pattern as the Team 7 USDA app."""
    import re
    import requests
    if _GEMINI_MODELS:
        return _GEMINI_MODELS
    names = []
    try:
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
                         headers={"x-goog-api-key": key}, timeout=6)
        if r.status_code == 200:
            for m in r.json().get("models", []):
                n = m.get("name", "").replace("models/", "")
                if "generateContent" in m.get("supportedGenerationMethods", []) and "flash" in n \
                        and not re.search(r"image|tts|audio|live|embed|thinking|exp", n):
                    names.append(n)
    except Exception:
        pass

    def version(n):
        v = re.search(r"gemini-(\d+(?:\.\d+)?)", n)
        return float(v.group(1)) if v else 0.0

    names.sort(key=lambda n: ("lite" not in n, "preview" in n, -version(n), n))
    _GEMINI_MODELS[:] = list(dict.fromkeys(names + ["gemini-flash-lite-latest", "gemini-flash-latest"]))
    return _GEMINI_MODELS


def ask_llm(messages):
    """AI analyst via the Gemini REST API (GEMINI_API_KEY in Streamlit secrets).
    Tries available Flash models in turn (404/429/5xx -> next); a key error stops at once.
    Returns the answer text, None when no key is set, or an 'unavailable' note so the built-in explanation shows."""
    import time
    import requests
    key = (secret("GEMINI_API_KEY") or "").strip()
    if not key:
        return None, "built-in engine (no API key configured)"
    convo = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages[-7:-1])
    body = {"systemInstruction": {"parts": [{"text": SYSTEM_PROMPT + "\n\nCONTEXT:\n" + context_text()}]},
            "contents": [{"role": "user", "parts": [{"text": f"CONVERSATION SO FAR:\n{convo or '(none)'}\n\nQUESTION: {messages[-1]['content']}"}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 4096}}
    deadline, errors = time.time() + 45, []
    for m in gemini_models(key):
        left = deadline - time.time()
        if left < 4:
            break
        try:
            r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent",
                              headers={"x-goog-api-key": key, "Content-Type": "application/json"}, json=body, timeout=min(30, left))
        except requests.RequestException as e:
            errors.append(f"{m}: {type(e).__name__}")
            continue
        if r.status_code in (404, 429, 500, 503):
            errors.append(f"{m}: HTTP {r.status_code}")
            if r.status_code == 404 and m in _GEMINI_MODELS:
                _GEMINI_MODELS.remove(m)
            continue
        if r.status_code != 200:
            return None, f"built-in engine (Gemini key error HTTP {r.status_code})"
        cand = r.json().get("candidates") or []
        text = "".join(p.get("text", "") for p in (cand[0].get("content", {}).get("parts", []) if cand else []))
        if text.strip():
            return text.strip(), f"Gemini ({m}), grounded on this app's results"
        errors.append(f"{m}: empty answer")
    return None, "built-in engine (Gemini unavailable: " + ("; ".join(errors[:3]) or "no model") + ")"


def secret(name):
    try:
        return st.secrets.get(name, None)
    except Exception:
        return None


# ---------------------------------------------------------------- header
st.markdown("""<div class="hero"><h1>Hotel Cancellation Risk Desk</h1>
<p>Score every booking at the moment it is made · rank by euros at risk · choose deposit, reminder or overbooking</p></div>""",
            unsafe_allow_html=True)
tabs = st.tabs(["📊 Overview", "🔎 Score a booking", "📋 Risk list", "⚖️ Policy simulator", "🧭 What drives risk", "🧪 Model & method", "🤖 AI analyst"])

# ================================================================ 1 OVERVIEW
with tabs[0]:
    d = R["data"]; th = R["threshold"]
    c = st.columns(5)
    kpi(c[0], f"{d['cancel_rate']:.0%}", "of 119,200 bookings cancelled")
    kpi(c[1], eur(d["revenue_cancelled"]), f"room revenue cancelled ({d['revenue_cancelled']/d['revenue_booked']:.0%} of booked)")
    kpi(c[2], f"{AUC:.2f}", "ROC-AUC on 2017 arrivals (model never saw them)")
    kpi(c[3], f"{R['capture_el']['gbm']:.0%}", "of cancelled revenue in the riskiest 20% (random = 20%)")
    kpi(c[4], eur(th["net_value"]), "net revenue protected, Jan–Aug 2017, at the 35% cut-off")
    st.write("")
    a, b = st.columns([1.25, 1])
    with a:
        cur = pd.DataFrame(R["capture_el_curve"])
        cur2 = pd.DataFrame(R["capture_curve"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=cur.top * 100, y=cur.capture * 100, name="Model: rank by € at risk", line=dict(color=BLACK, width=4)))
        fig.add_trace(go.Scatter(x=cur2.top * 100, y=cur2.capture * 100, name="Model: rank by risk % only", line=dict(color=GOLD, width=3)))
        fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], name="Random targeting", line=dict(color=GRAY, dash="dash")))
        fig.add_vline(x=20, line_color=CRIMSON, line_dash="dot")
        fig.update_layout(title="Share of cancelled revenue caught vs. share of bookings acted on",
                          xaxis_title="% of 2017 bookings flagged (riskiest first)", yaxis_title="% of cancelled revenue")
        st.plotly_chart(style(fig, 400), width="stretch")
    with b:
        tiers = te.groupby("tier").agg(bookings=("risk", "size"), cancel=("is_canceled", "mean"), rev=("revenue", "sum")).reindex(["High", "Medium", "Low"])
        fig = go.Figure(go.Bar(x=tiers.index, y=tiers.cancel * 100, marker_color=[TIER_COLOR[t] for t in tiers.index],
                               text=[f"{v:.0%}<br>{n:,} bookings" for v, n in zip(tiers.cancel, tiers.bookings)], textposition="outside"))
        fig.update_layout(title="Actual 2017 cancellation rate by risk tier", yaxis_title="% cancelled", yaxis_range=[0, 100])
        st.plotly_chart(style(fig, 400), width="stretch")
    st.markdown(f"""<div class="note"><b>How to use this desk (revenue manager):</b> ① <b>Score a booking</b> as it arrives to get its risk,
    tier and recommended action. ② Open the <b>Risk list</b> each morning to work the bookings with the most euros at risk.
    ③ Use the <b>Policy simulator</b> to set the cut-off with your own cost assumptions. Risk tiers: <b>High</b> ≥ 35% · <b>Medium</b> 20–35% · <b>Low</b> &lt; 20%.</div>""",
                unsafe_allow_html=True)

# ================================================================ 2 SCORE A BOOKING
with tabs[1]:
    st.subheader("Score a new booking")
    st.caption("Enter what the reservation system knows at the moment of booking. Defaults describe a typical online-agency booking at the City Hotel.")
    f1, f2, f3, f4 = st.columns(4)
    hotel = f1.selectbox("Hotel", CHOICES["hotel"], index=CHOICES["hotel"].index("City Hotel"))
    arrival = f1.date_input("Arrival date", value=date(2017, 7, 14))
    lead = f1.number_input("Lead time (days before arrival)", 0, 737, 120)
    wkend = f2.number_input("Weekend nights", 0, 19, 1)
    wk = f2.number_input("Week nights", 0, 50, 2)
    adr = f2.number_input("Daily rate (€)", 0.0, 1000.0, 110.0, step=5.0)
    adults = f3.number_input("Adults", 0, 10, 2)
    children = f3.number_input("Children", 0, 5, 0)
    requests = f3.number_input("Special requests", 0, 5, 0)
    deposit = f4.selectbox("Deposit", CHOICES["deposit_type"], index=CHOICES["deposit_type"].index("No Deposit"))
    segment = f4.selectbox("Market segment", CHOICES["market_segment"], index=CHOICES["market_segment"].index("Online TA"))
    cust = f4.selectbox("Customer type", CHOICES["customer_type"], index=CHOICES["customer_type"].index("Transient"))
    with st.expander("More booking details (agent, history, room, meal)"):
        g1, g2, g3, g4 = st.columns(4)
        agents = ["None"] + [a for a in TOP_AGENTS] + ["Other"]
        agent = g1.selectbox("Travel agent ID", agents, index=agents.index("9.0") if "9.0" in agents else 0,
                             format_func=lambda a: "No agent" if a == "None" else ("Other agent" if a == "Other" else f"Agent {a.replace('.0','')}"))
        channel = g1.selectbox("Distribution channel", CHOICES["distribution_channel"], index=CHOICES["distribution_channel"].index("TA/TO"))
        prev_c = g2.number_input("Prior cancellations", 0, 26, 0)
        prev_k = g2.number_input("Prior stays kept", 0, 72, 0)
        repeat = g3.selectbox("Repeat guest", ["No", "Yes"])
        room = g3.selectbox("Room type reserved", CHOICES["reserved_room_type"], index=0)
        meal = g4.selectbox("Meal plan", CHOICES["meal"], index=CHOICES["meal"].index("BB"))
        wait = g4.number_input("Waiting-list days", 0, 400, 0)
        company = g4.selectbox("Company account", ["No", "Yes"])
    row = pd.DataFrame([dict(
        hotel=hotel, lead_time=lead, arrival_date_year=arrival.year, arrival_date_month=MONTHS[arrival.month - 1],
        arrival_date_week_number=int(arrival.isocalendar()[1]), arrival_date_day_of_month=arrival.day,
        stays_in_weekend_nights=wkend, stays_in_week_nights=wk, adults=adults, children=children, babies=0, meal=meal,
        market_segment=segment, distribution_channel=channel, is_repeated_guest=int(repeat == "Yes"),
        previous_cancellations=prev_c, previous_bookings_not_canceled=prev_k, reserved_room_type=room,
        deposit_type=deposit, agent=agent if agent != "Other" else "999", company="1" if company == "Yes" else "NULL",
        days_in_waiting_list=wait, customer_type=cust, adr=adr, total_of_special_requests=requests)])
    row = features(row, TOP_AGENTS)
    risk = float(model.predict_proba(row[FEATURES])[:, 1][0])
    tier = "High" if risk >= THRESH_HIGH else ("Medium" if risk >= THRESH_MED else "Low")
    revenue = float(row["revenue"].iloc[0])
    contrib, base = contributions(row)

    def shown(i):
        val = row["lead_time"].iloc[0] if i == "lead_time_log" else row[i].iloc[0]
        if i == "agent_grp":
            val = "none" if val == "None" else str(val).replace("A", "").replace(".0", "")
        if isinstance(val, (float, np.floating)):
            val = f"{val:,.0f}"
        return f"{LABELS.get(i, i)} = {val}"
    st.write("")
    v1, v2 = st.columns([1, 1.4])
    with v1:
        st.markdown(f"""<div class="verdict" style="background:{TIER_COLOR[tier]}">
        <div style="font-size:0.95rem;opacity:.9">Cancellation risk</div>
        <div style="font-size:3rem;font-weight:800;line-height:1">{risk:.0%}</div>
        <div style="font-size:1.15rem;font-weight:700;margin-top:4px">{tier} risk tier</div></div>""", unsafe_allow_html=True)
        st.write("")
        m1, m2 = st.columns(2)
        m1.metric("Booking revenue", eur(revenue))
        m2.metric("Expected loss (risk × revenue)", eur(risk * revenue))
        st.markdown(f'<div class="note"><b>Recommended action:</b> {ACTIONS[tier]}</div>', unsafe_allow_html=True)
        similar = te[(te.tier == tier)]
        st.caption(f"Reality check: of 2017 bookings the model put in the {tier} tier, {similar.is_canceled.mean():.0%} actually cancelled.")
    with v2:
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(8)[::-1]
        fig = go.Figure(go.Bar(x=top.values, y=[shown(i) for i in top.index], orientation="h",
                               marker_color=[CRIMSON if v > 0 else BLACK for v in top.values]))
        fig.update_layout(title="Why this score: what pushes risk up (crimson) or down (black)",
                          xaxis_title="Effect on risk (log-odds contribution)")
        st.plotly_chart(style(fig, 380), width="stretch")
    drivers = [(shown(i), float(v), f"{'+' if v > 0 else '−'}{abs(v):.2f}") for i, v in contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(6).items()]
    ctx = dict(risk=risk, tier=tier, revenue=revenue, expected_loss=risk * revenue, drivers=drivers)
    st.session_state["booking"] = dict(ctx, desc=(
        f"{hotel}, arrival {arrival:%d %b %Y}, booked {lead} days ahead, {wkend + wk} nights at €{adr:.0f}/night, {adults} adults/{children} children, "
        f"{requests} special requests, deposit '{deposit}', segment '{segment}', customer '{cust}', agent {agent}, prior cancellations {prev_c}, prior stays kept {prev_k}"))
    st.markdown('<div class="note">🤖 Want this in plain words? Open the <b>AI analyst</b> tab and click <b>“Explain the booking I just scored”</b>.</div>',
                unsafe_allow_html=True)

# ================================================================ 3 RISK LIST
with tabs[2]:
    st.subheader("Morning risk list — 2017 bookings ranked by euros at risk")
    st.caption("Demo uses the 40,619 held-out 2017 arrivals the model never saw. Work from the top: these rows carry the most expected lost revenue.")
    c1, c2, c3 = st.columns(3)
    h = c1.multiselect("Hotel", CHOICES["hotel"], default=CHOICES["hotel"])
    mo = c2.multiselect("Arrival month", MONTHS[:8], default=MONTHS[:8])
    tsel = c3.multiselect("Tier", ["High", "Medium", "Low"], default=["High", "Medium"])
    v = te[te.hotel.isin(h) & te.arrival_date_month.isin(mo) & te.tier.isin(tsel)].sort_values("expected_loss", ascending=False)
    k = st.columns(4)
    kpi(k[0], f"{len(v):,}", "bookings in view")
    kpi(k[1], eur(v.expected_loss.sum()), "expected revenue at risk")
    kpi(k[2], f"{v.is_canceled.mean():.0%}" if len(v) else "–", "actually cancelled (hindsight check)")
    kpi(k[3], eur(v.loc[v.is_canceled == 1, "revenue"].sum()), "cancelled revenue in this list")
    st.write("")
    show = v[["hotel", "arrival_date", "lead_time", "total_nights", "adr", "deposit_type", "market_segment", "total_of_special_requests",
              "revenue", "risk", "expected_loss", "tier", "is_canceled"]].head(300).copy()
    show.columns = ["Hotel", "Arrival", "Lead (days)", "Nights", "Rate €", "Deposit", "Segment", "Requests", "Revenue €", "Risk", "Expected loss €", "Tier", "Cancelled (actual)"]
    show["Arrival"] = show["Arrival"].dt.date
    show["Cancelled (actual)"] = show["Cancelled (actual)"].map({1: "Yes", 0: "No"})
    show["Risk"] = (show["Risk"] * 100).round(0)
    for c_ in ["Rate €", "Revenue €", "Expected loss €"]:
        show[c_] = show[c_].round(0).astype(int)
    st.dataframe(show, width="stretch", height=420, hide_index=True,
                 column_config={"Risk": st.column_config.ProgressColumn("Risk", format="%.0f%%", min_value=0, max_value=100),
                                "Revenue €": st.column_config.NumberColumn(format="localized"),
                                "Expected loss €": st.column_config.NumberColumn(format="localized"),
                                "Rate €": st.column_config.NumberColumn(format="localized")})
    st.download_button("⬇ Download full list (CSV)", v.to_csv(index=False).encode(), "risk_list.csv", "text/csv")

# ================================================================ 4 POLICY SIMULATOR
with tabs[3]:
    st.subheader("Set the cut-off with your own economics")
    s1, s2, s3 = st.columns(3)
    rec = s1.slider("Revenue recovered when we act on a booking that cancels", 0.0, 1.0, 0.50, 0.05,
                    help="Deposit kept, room resold through overbooking, or guest persuaded to keep the stay.")
    fr = s2.slider("Cost of acting on a guest who would have shown (share of stay)", 0.0, 1.0, 0.60, 0.05,
                   help="Walk cost if overbooked + goodwill or lost bookings from asking for a deposit.")
    y, p, r = te.is_canceled.values, te.risk.values, te.revenue.values
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    vals = np.array([rec * r[(p >= t) & (y == 1)].sum() - fr * r[(p >= t) & (y == 0)].sum() for t in grid])
    best_t = float(grid[vals.argmax()])
    breakeven = fr / (rec + fr) if rec + fr > 0 else 0.5
    t = s3.slider("Risk cut-off for action", 0.05, 0.95, THRESH_HIGH, 0.01, help="Default 35% = the cut-off chosen on Sep–Dec 2016 data, before the model saw 2017.")
    flag = p >= t
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    net = rec * r[flag & (y == 1)].sum() - fr * r[flag & (y == 0)].sum()
    st.session_state["sim"] = dict(rec=rec, fr=fr, t=t, net=net, flagged=float(flag.mean()), recall=tp / max(tp + fn, 1),
                                   precision=tp / max(tp + fp, 1), best=best_t)
    k = st.columns(5)
    kpi(k[0], eur(net), "net revenue protected (Jan–Aug 2017)")
    kpi(k[1], f"{flag.mean():.0%}", "of bookings get an action")
    kpi(k[2], f"{tp/(tp+fn):.0%}", "of cancellations caught (recall)")
    kpi(k[3], f"{tp/max(tp+fp,1):.0%}", "of flagged bookings really cancel (precision)")
    kpi(k[4], f"{best_t:.0%}", "best cut-off on 2017 with these costs (hindsight)")
    fig = go.Figure(go.Scatter(x=grid * 100, y=vals / 1e6, line=dict(color=BLACK, width=4), name="Net value"))
    fig.add_vline(x=t * 100, line_color=CRIMSON, annotation_text=f"your cut-off {t:.0%}")
    fig.add_vline(x=best_t * 100, line_color=GOLD, line_dash="dash", annotation_text="best", annotation_position="bottom right")
    fig.add_hline(y=0, line_color=GRAY)
    fig.update_layout(title="Net revenue protected at each cut-off", xaxis_title="Risk cut-off (%)", yaxis_title="€ millions, Jan–Aug 2017")
    st.plotly_chart(style(fig, 380), width="stretch")
    st.markdown(f'<div class="note">Rule of thumb: if risk scores were exact probabilities you would act above <b>cost ÷ (recovery + cost) = {breakeven:.0%}</b>. '
                'In 2017 more guests cancelled than in the training years (39% vs 36%), so the scores run low and a lower cut-off pays. '
                'Higher walk costs push the cut-off up; easier resale pushes it down. The 35% default was fixed on 2016 data, before looking at 2017.</div>', unsafe_allow_html=True)

# ================================================================ 5 DRIVERS
with tabs[4]:
    st.subheader("What drives cancellation risk")
    a, b = st.columns(2)
    with a:
        pi = pd.Series(R["perm"]).sort_values(ascending=False).head(10)[::-1]
        fig = go.Figure(go.Bar(x=pi.values, y=[LABELS.get(i, i) for i in pi.index], orientation="h", marker_color=GOLD,
                               marker_line_color=BLACK, marker_line_width=1))
        fig.update_layout(title="Drop in AUC when each driver is scrambled (2017 test)", xaxis_title="AUC lost")
        st.plotly_chart(style(fig, 420), width="stretch")
    with b:
        dsel = st.selectbox("See how risk moves with…", ["Lead time", "Special requests", "Deposit type", "Market segment"])
        if dsel == "Lead time":
            g = te.assign(g=pd.cut(te.lead_time, [-1, 7, 30, 90, 180, 365, 999], labels=["0–7", "8–30", "31–90", "91–180", "181–365", "366+"]))
        elif dsel == "Special requests":
            g = te.assign(g=te.total_of_special_requests.clip(upper=3).map({0: "0", 1: "1", 2: "2", 3: "3+"}))
        elif dsel == "Deposit type":
            g = te.assign(g=te.deposit_type)
        else:
            g = te.assign(g=te.market_segment)
        s = g.groupby("g", observed=True).agg(actual=("is_canceled", "mean"), predicted=("risk", "mean"), n=("risk", "size"))
        fig = go.Figure([go.Bar(x=s.index.astype(str), y=s.actual * 100, name="Actual 2017", marker_color=BLACK),
                         go.Bar(x=s.index.astype(str), y=s.predicted * 100, name="Model predicted", marker_color=GOLD)])
        fig.update_layout(title=f"Cancellation rate by {dsel.lower()}", yaxis_title="%", barmode="group")
        st.plotly_chart(style(fig, 420), width="stretch")
    st.markdown("""<div class="note"><b>Plain-language reading:</b> bookings made far ahead, through certain travel agents, with no special requests,
    or by guests who cancelled before are the riskiest. A guest who asks for something (a crib, a high floor) is committing to the stay.
    <b>Caution:</b> 'Non Refund' deposits cancel 99.8% of the time in this data — a known group/agency-block artifact; without that field the model still scores AUC 0.83.</div>""",
                unsafe_allow_html=True)

# ================================================================ 6 METHOD
with tabs[5]:
    st.subheader("How the model was built and tested")
    m = R["models"]
    tbl = pd.DataFrame([dict(Model=v["name"], **{"CV AUC (train, 4 time folds)": f"{v['cv_auc']:.3f} ± {v['cv_sd']:.3f}",
                                                    "Train AUC": f"{v['train_auc']:.3f}", "Test AUC 2017": f"{v['test_auc']:.3f}",
                                                    "Test PR-AUC": f"{v['test_prauc']:.3f}",
                                                    "Top-20% € captured": f"{R['capture_el'][k]:.0%}"}) for k, v in m.items()])
    st.dataframe(tbl, hide_index=True, width="stretch")
    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        cols = {"logit": GRAY, "rf": GOLD, "gbm": BLACK}
        for k2, (x, yv) in R["roc"].items():
            fig.add_trace(go.Scatter(x=x, y=yv, name=f"{m[k2]['name']} ({m[k2]['test_auc']:.3f})", line=dict(color=cols[k2], width=3 if k2 == "gbm" else 2)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="Random", line=dict(color="#bbb", dash="dash")))
        fig.update_layout(title="ROC curves, 2017 hold-out", xaxis_title="False-positive rate", yaxis_title="True-positive rate")
        st.plotly_chart(style(fig, 400), width="stretch")
    with b:
        sv = pd.Series(R["sens"])
        fig = go.Figure(go.Bar(y=sv.index[::-1], x=sv.values[::-1], orientation="h",
                               marker_color=[CRIMSON if ("Random" in i or "country" in i) else (BLACK if i == "Final model" else GOLD) for i in sv.index[::-1]],
                               text=[f"{x:.3f}" for x in sv.values[::-1]], textposition="outside"))
        fig.update_layout(title="Sensitivity tests (test AUC) — crimson = inflated, not used", xaxis_range=[0.7, 0.95])
        st.plotly_chart(style(fig, 400), width="stretch")
    st.markdown("""<div class="note"><b>Design decisions:</b> train on Jul 2015–Dec 2016 arrivals, test once on Jan–Aug 2017 (mirrors real use) ·
    tuned with 4-fold time-series cross-validation · six leakage fields removed (reservation status, assigned room, parking, booking changes, country) ·
    isotonic calibration tested but kept raw scores (it worsened Brier from 0.157 to 0.161) · selected gradient boosting: best CV AUC and best test AUC.
    A random split would have reported 0.89 — and 0.91 with leaky fields — numbers this desk could never deliver in production.</div>""", unsafe_allow_html=True)
    st.caption("Data: Antonio, de Almeida & Nunes (2019), Hotel booking demand datasets, Data in Brief 22, 41–49. Built by Eann Gatuna · QM 389 · Purdue University.")

# ================================================================ 7 AI ANALYST
with tabs[6]:
    st.subheader("Ask the AI analyst")
    st.caption("Grounded: the analyst sees only this app's results, the last booking you scored and your current policy-simulator settings. "
               "Answers come from Google Gemini; if Gemini is unavailable, a built-in engine answers from the same results.")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    starters = ["Explain the booking I just scored", "Which bookings should I call first this morning?", "What drives cancellations the most?",
                "What cut-off should I use, and why?", "How good is the model, honestly?", "How would I use this desk every day?"]
    clicked = None
    for row in (starters[:3], starters[3:]):
        cols = st.columns(3)
        for c_, s_ in zip(cols, row):
            if c_.button(s_, width="stretch"):
                clicked = s_
    box = st.container()
    q = st.chat_input("Ask about a booking, the risk list, the cut-off, the drivers or the model") or clicked
    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        with st.spinner("Analyst is reading the desk…"):
            ans, src = ask_llm(st.session_state.chat)
        if not ans:
            ans = rule_answer(q)
        st.session_state.chat.append({"role": "assistant", "content": ans, "src": src})
    with box:
        for msg in st.session_state.chat:
            with st.chat_message(msg["role"], avatar="🧑‍💼" if msg["role"] == "user" else "🏨"):
                st.markdown(msg["content"])
                if msg.get("src"):
                    st.caption(f"Answered by: {msg['src']}")
    if st.session_state.chat and st.button("Clear conversation"):
        st.session_state.chat = []
        st.rerun()
