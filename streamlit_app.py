"""Streamlit front end for the incident priority API, written for service-desk users.

Design rules: plain language first (no model jargon on the main screens), every number
phrased as "x in 100", a suggested action for each result, and the technical detail
tucked into "For data scientists" expanders.

The UI never loads the model: it calls FastAPI (/predict, /forecast, /model-info).
Run (API already on port 8000):   streamlit run streamlit_app.py
"""
import json
import os
from datetime import datetime, time
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
REF = ARTIFACTS / "reference_sample.csv"

MODEL_NAMES = {"xgboost_tuned": "XGBoost (tuned)", "lightgbm_tuned": "LightGBM (tuned)",
               "random_forest_engineered": "Random forest", "lightgbm_tuned_selected": "LightGBM (tuned, top-10 features)",
               "lightgbm_engineered": "LightGBM (default settings)", "logreg_engineered": "Logistic regression",
               "lightgbm_baseline": "Internship model (LightGBM)", "logreg_baseline": "Internship logistic regression"}
CATEGORY_LABELS = {"application": "Application", "subapplication": "Sub-application", "computer": "Computer",
                   "storage": "Storage", "database": "Database", "hardware": "Hardware",
                   "networkcomponents": "Network", "displaydevice": "Display device",
                   "officeelectronics": "Office electronics", "software": "Software",
                   "applicationcomponent": "Application component", "Phone": "Phone", "Unknown": "Unknown"}


# ------------------------------------------------------------------ helpers
@st.cache_data
def reference_options():
    ref = pd.read_csv(REF)
    subcats = ref.groupby("CI_Cat")["CI_Subcat"].agg(lambda s: sorted(s.dropna().unique())).to_dict()
    cis = ref.groupby("CI_Subcat")["CI_Name"].agg(lambda s: s.value_counts().index[:40].tolist()).to_dict()
    wbs = ref["WBS"].value_counts().index[:60].tolist()
    return sorted(ref["CI_Cat"].dropna().unique()), subcats, cis, wbs


def call(method, path, **kw):
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=10, **kw)
        return r.json() if r.ok else {"error": r.text}
    except requests.RequestException as exc:
        return {"error": str(exc)}


def one_in(p):
    """0.007 -> 'about 1 in 140';  0.84 -> 'about 8 in 10'."""
    if p >= 0.15:
        return f"about {round(p * 10)} in 10"
    if p <= 0:
        return "almost none"
    return f"about 1 in {max(2, round(1 / p)):,}"


def pct(v):
    return "under 1%" if 0 < v < 0.01 else f"{v:.0%}"


def explain(factor, ticket):
    """Turn one model contribution into a sentence a service-desk lead can read."""
    f, v, c = factor["feature"], factor["value"], factor["contribution_log_odds"]
    when = datetime.strptime(ticket["Open_Time"], "%d-%m-%Y %H:%M")
    weekend = when.weekday() >= 5
    office = 8 <= when.hour < 17 and not weekend
    if f == "WBS_target_enc":
        text = f"Project code {ticket['WBS']}: {pct(v)} of its past tickets were urgent"
    elif f == "CI_Name_target_enc":
        text = (f"System {ticket['CI_Name']}: {pct(v)} of its past tickets were urgent"
                if v > 0 else f"System {ticket['CI_Name']} has no urgent tickets on record")
    elif f == "CI_Subcat_target_enc":
        text = f"{ticket['CI_Subcat']} systems: {pct(v)} of past tickets were urgent"
    elif f == "CI_Name_freq":
        text = (f"System {ticket['CI_Name']} is new to the service desk" if v == 0 else
                f"System {ticket['CI_Name']} has {int(v):,} past tickets"
                + (" (a routine, frequently logged system)" if v > 200 else " (rarely ticketed)"))
    elif f == "WBS_freq":
        text = f"Project code {ticket['WBS']} has {int(v):,} past tickets" + (" (routine)" if v > 1000 else "")
    elif f.startswith("Category_"):
        text = f"Ticket type: {f.replace('Category_', '').replace('_', ' ')}"
    elif f in ("ci_tickets_prev_24h", "ci_tickets_prev_7d"):
        window = "24 hours" if f.endswith("24h") else "7 days"
        text = f"{int(v)} other tickets on this system in the previous {window}"
    elif f == "desk_tickets_prev_1h":
        text = f"{int(v)} tickets reached the service desk in the hour before"
    elif f in ("hour_sin", "hour_cos", "open_hour", "is_business_hours", "shift_night"):
        text = f"Logged at {when:%H:%M}, " + ("inside office hours" if office else "outside office hours")
    elif f in ("open_dayofweek", "dow_sin", "dow_cos", "is_weekend"):
        text = f"Logged on a {when:%A}" + (" (weekend)" if weekend else "")
    elif f in ("open_month", "open_day", "is_month_end"):
        text = f"Time of month/year ({when:%d %b})"
    elif f.startswith(("CI_Subcat_", "ci_cat_subcat_", "CI_Cat_")):
        name = f.split("|")[-1].replace("CI_Subcat_", "").replace("CI_Cat_", "").replace("ci_cat_subcat_", "")
        text = f"System type: {name}"
    else:
        text = f.replace("_", " ")
    strength = "strongly" if abs(c) > 1 else ("" if abs(c) > 0.4 else "slightly")
    direction = "raises" if c > 0 else "lowers"
    return text, " ".join(w for w in (strength, direction) if w) + " urgency", c > 0


def gauge(p, thr):
    """A simple horizontal bar with the review threshold marked."""
    pct = min(max(p, 0.0), 1.0) * 100
    colour = "#c62828" if p >= max(0.5, thr) else ("#e08a00" if p >= thr else "#2e7d32")
    html = f"""<div style="margin:14px 0 4px;position:relative;height:16px;border-radius:999px;background:#eef0f4">
      <div style="width:{pct:.1f}%;height:16px;border-radius:999px;background:{colour}"></div>
      <div style="position:absolute;left:{thr*100:.1f}%;top:-5px;height:26px;border-left:2px dashed #555"></div>
    </div>
    <div style="display:flex;justify-content:space-between;color:#6b7280;font-size:.78rem">
      <span>Routine</span><span style="margin-left:{max(thr*100-8,0):.0f}%">review line</span><span>Urgent</span>
    </div>"""
    return " ".join(line.strip() for line in html.splitlines())


# ------------------------------------------------------------------ page
st.set_page_config(page_title="Incident Priority Prediction", page_icon="🎫", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1150px;}
.card {border-radius: 16px; padding: 22px 26px; border: 1px solid rgba(0,0,0,.07);}
.big {font-size: 2.6rem; font-weight: 700; line-height: 1.1; margin: 4px 0 2px;}
.muted {color: #6b7280; font-size: .92rem;}
.pill {display:inline-block; padding: 3px 10px; border-radius: 999px; font-size: .8rem; font-weight: 600;}
.reason {padding: 9px 12px; border-radius: 10px; margin-bottom: 7px; font-size: .95rem;}
.kpi {border-radius: 14px; padding: 16px 18px; background: #f5f6fb; height: 100%;}
.kpi b {font-size: 1.9rem; display:block; line-height:1.15;}
</style>""", unsafe_allow_html=True)

health = call("GET", "/health")
info = call("GET", "/model-info")
left, right = st.columns([3, 1])
with left:
    st.title("🎫 Incident Priority Prediction")
    st.markdown('<span class="muted">Spots tickets that are likely to become <b>urgent (Priority 1 or 2)</b> '
                'the moment they are logged, so the right team can act before the incident escalates.</span>',
                unsafe_allow_html=True)
with right:
    ok = health.get("model_loaded")
    bg, fg = ("#e8f5e9", "#2e7d32") if ok else ("#fdecea", "#c62828")
    st.markdown(f'<br><span class="pill" style="background:{bg};color:{fg}">● '
                f'{"Service online" if ok else "Service offline"}</span>', unsafe_allow_html=True)

# ---- objective: what problem this solves in production
_m = json.loads((ARTIFACTS / "metrics.json").read_text()) if (ARTIFACTS / "metrics.json").exists() else {}
_t = _m.get("test", {})
_b = _m.get("baseline_internship_test", {}).get("flag_rate")
_catch = f"{round(_t['recall'] * 100)} of every 100" if _t else "most"
_review = f"{round(_t['flag_rate'] * 100)} of every 100" if _t else "a small share of"
_fewer = f" ({1 - _t['flag_rate'] / _b:.0%} fewer than the previous approach)" if _t and _b else ""
o1, o2, o3 = st.columns(3, gap="medium")
o1.markdown("""<div class="kpi"><div style="font-weight:700;margin-bottom:6px">⚠️ The problem</div>
    Urgent incidents are rare (about 1 in 65 tickets) and are usually recognised only after someone triages
    them by hand. By then an outage may already be hitting users, and agents cannot check every new ticket.</div>""",
                unsafe_allow_html=True)
o2.markdown("""<div class="kpi"><div style="font-weight:700;margin-bottom:6px">🎯 What this tool does</div>
    Scores every new ticket the moment it is logged, using only what is known then (affected system, project code,
    ticket type, time, and recent bursts of tickets), flags the likely-urgent ones with plain reasons, and
    forecasts ticket volume for the next 4 weeks for staffing.</div>""", unsafe_allow_html=True)
o3.markdown(f"""<div class="kpi"><div style="font-weight:700;margin-bottom:6px">✅ Result in production</div>
    Catches <strong>{_catch}</strong> urgent tickets while sending only <strong>{_review}</strong> tickets for review{_fewer}.
    It monitors incoming tickets and retrains itself when patterns change.</div>""", unsafe_allow_html=True)
st.write("")

tab_check, tab_forecast, tab_perf = st.tabs(["🔎 Check a ticket", "📅 Weekly ticket forecast", "📊 How well it works"])

# ------------------------------------------------------------------ check a ticket
with tab_check:
    if not REF.exists():
        st.warning("Run training first (artifacts/reference_sample.csv missing).")
    else:
        cats, subcats, cis, wbs = reference_options()
        st.markdown("##### Ticket details")
        c1, c2, c3 = st.columns(3)
        ci_cat = c1.selectbox("Affected system type", cats, format_func=lambda c: CATEGORY_LABELS.get(c, c.title()),
                              index=cats.index("application") if "application" in cats else 0)
        ci_sub = c2.selectbox("System sub-type", subcats.get(ci_cat, ["Unknown"]))
        category = c3.selectbox("Ticket type", ["incident", "request for information", "complaint"],
                                format_func=str.capitalize)
        c1, c2, c3, c4 = st.columns([1.2, 1.2, 1, 0.8])
        ci_choices = cis.get(ci_sub, []) + ["Other / new system"]
        ci_pick = c1.selectbox("Affected system (ID)", ci_choices)
        ci_name = c1.text_input("System ID", "NEWCI0001") if ci_pick == "Other / new system" else ci_pick
        wbs_pick = c2.selectbox("Project / cost code (WBS)", wbs)
        d = c3.date_input("Logged on", datetime(2014, 3, 20))
        t = c4.time_input("Time", time(9, 15))
        go = st.button("Check urgency", type="primary", width="stretch")

        if go:
            ticket = {"CI_Name": ci_name, "CI_Cat": ci_cat, "CI_Subcat": ci_sub, "WBS": wbs_pick,
                      "Category": category, "Open_Time": datetime.combine(d, t).strftime("%d-%m-%Y %H:%M")}
            res = call("POST", "/predict", json=ticket)
            if "error" in res:
                st.error("The service could not score this ticket: " + res["error"])
            else:
                p, thr = res["high_priority_probability"], res["threshold"]
                if p >= max(0.5, thr):
                    level, bg, fg, action = ("Likely urgent", "#fdecea", "#c62828",
                                             "Escalate now: assign a senior engineer and notify the incident manager.")
                elif p >= thr:
                    level, bg, fg, action = ("Watch closely", "#fff4e0", "#b26a00",
                                             "Review within the hour and confirm impact with the user.")
                else:
                    level, bg, fg, action = ("Routine", "#e8f5e9", "#2e7d32",
                                             "Handle in the normal queue.")
                a, b = st.columns([1, 1.25], gap="large")
                with a:
                    st.markdown(f"""<div class="card" style="background:{bg}">
                        <div class="muted">Urgency check</div>
                        <div class="big" style="color:{fg}">{level}</div>
                        <div style="font-size:1.02rem;margin-top:6px">Tickets like this become urgent <b>{one_in(p)}</b> times
                        <span class="muted">(chance {p:.1%}; normally about 1 in 65)</span>.</div>
                        {gauge(p, thr)}
                        <div style="margin-top:14px"><b>Suggested action:</b> {action}</div></div>""",
                                unsafe_allow_html=True)
                with b:
                    st.markdown("##### Why")
                    for factor in res.get("top_factors", [])[:5]:
                        text, effect, up = explain(factor, ticket)
                        icon, tint = ("▲", "#fdecea") if up else ("▼", "#e8f5e9")
                        colour = "#c62828" if up else "#2e7d32"
                        st.markdown(f'<div class="reason" style="background:{tint}"><b style="color:{colour}">{icon}</b> '
                                    f'{text} <span class="muted">· {effect}</span></div>', unsafe_allow_html=True)
                    st.caption("Reasons are the five factors that moved this ticket's score the most.")
                with st.expander("For data scientists: raw model output"):
                    st.json(res)

# ------------------------------------------------------------------ forecast
with tab_forecast:
    f = call("GET", "/forecast")
    if "error" in f:
        st.warning("Forecast unavailable: " + f["error"])
    else:
        fc = pd.DataFrame(f["forecast"])
        nxt = fc.iloc[0]
        st.markdown(f"""<div class="card" style="background:#f5f6fb">
            <div class="muted">Next week (week ending {pd.to_datetime(nxt['week']):%d %b %Y})</div>
            <div class="big">≈ {nxt['forecast']:,.0f} tickets</div>
            <div>Most likely between <b>{nxt['lower_80']:,.0f}</b> and <b>{nxt['upper_80']:,.0f}</b>
            (8 weeks out of 10 land in this range).</div></div>""", unsafe_allow_html=True)
        st.write("")
        hist = pd.DataFrame(f["recent_history"]).rename(columns={"tickets": "value"}).assign(series="Actual tickets")
        fut = fc.rename(columns={"forecast": "value"}).assign(series="Forecast")
        both = pd.concat([hist, fut[["week", "value", "series"]]])
        band = alt.Chart(fc).mark_area(opacity=0.18, color="#4f46e5").encode(
            x=alt.X("week:T", title=None), y=alt.Y("lower_80:Q", title="Tickets per week"), y2="upper_80:Q")
        lines = alt.Chart(both).mark_line(point=True).encode(
            x="week:T", y="value:Q",
            color=alt.Color("series:N", scale=alt.Scale(domain=["Actual tickets", "Forecast"], range=["#334155", "#4f46e5"]),
                            legend=alt.Legend(title=None, orient="top")),
            strokeDash=alt.StrokeDash("series:N", scale=alt.Scale(domain=["Actual tickets", "Forecast"], range=[[1, 0], [5, 3]]),
                                      legend=None),
            tooltip=[alt.Tooltip("week:T", title="Week ending"), alt.Tooltip("value:Q", title="Tickets", format=",.0f")])
        st.altair_chart((band + lines).properties(height=320), width="stretch")
        table = fc.assign(week=pd.to_datetime(fc["week"]).dt.strftime("%d %b %Y")).rename(columns={
            "week": "Week ending", "forecast": "Expected tickets", "lower_80": "Likely low", "upper_80": "Likely high"})
        st.dataframe(table.style.format({"Expected tickets": "{:,.0f}", "Likely low": "{:,.0f}", "Likely high": "{:,.0f}"}),
                     hide_index=True, width="stretch")
        with st.expander("For data scientists: how this forecast is made"):
            st.markdown(f"Model **{f['selected_model']}**, chosen by {f['selection']}. The range is the "
                        f"{f['interval_method']}. Weeks after March 2014 come from the synthetic continuation "
                        "described in the README.")

# ------------------------------------------------------------------ performance
with tab_perf:
    if "error" in info:
        st.warning("Model information unavailable")
    else:
        mfile = ARTIFACTS / "metrics.json"
        m = json.loads(mfile.read_text()) if mfile.exists() else {}
        test, cm = info["test"], info["test_confusion"]
        base_flag = m.get("baseline_internship_test", {}).get("flag_rate")
        fewer = (1 - test["flag_rate"] / base_flag) if base_flag else None
        total = sum(cm.values())
        st.markdown("##### Tested on 9,046 past tickets the model had never seen")
        k = st.columns(4)
        kpis = [(f"{round(test['recall'] * 100)} of 100", "urgent tickets are caught"),
                (f"{round(test['flag_rate'] * 100)} of 100", "tickets are sent for review"),
                (f"1 in {round(1 / test['precision'])}", "flagged tickets turn out urgent"),
                (f"{fewer:.0%} fewer" if fewer else "-", "reviews than the internship model, for the same catch rate")]
        for col, (big, small) in zip(k, kpis):
            col.markdown(f'<div class="kpi"><b>{big}</b><span class="muted">{small}</span></div>', unsafe_allow_html=True)
        st.write("")
        st.markdown(f"Out of **{total:,}** test tickets: **{cm['tp']}** urgent tickets caught, **{cm['fn']}** missed, "
                    f"**{cm['fp']:,}** routine tickets reviewed as a precaution, and **{cm['tn']:,}** correctly left in the normal queue.")
        tiles = [("✅", cm["tp"], "urgent tickets caught early", "#e8f5e9"),
                 ("❌", cm["fn"], "urgent tickets missed", "#fdecea"),
                 ("👀", cm["fp"], "routine tickets double-checked", "#fff4e0"),
                 ("📥", cm["tn"], "routine tickets left in the queue", "#f1f5f9")]
        for col, (icon, n, label, bg) in zip(st.columns(4), tiles):
            col.markdown(f'<div class="kpi" style="background:{bg}">{icon} <b>{n:,}</b>'
                         f'<span class="muted">{label}</span></div>', unsafe_allow_html=True)
        st.write("")

    st.markdown("##### Health check")
    drift, decision = ARTIFACTS / "drift_summary.json", ARTIFACTS / "retraining_decision.json"
    if drift.exists():
        d = json.loads(drift.read_text())
        dec = json.loads(decision.read_text()) if decision.exists() else {}
        if dec.get("triggered"):
            st.markdown(f"""<div class="card" style="background:#fff4e0"><b>🟠 Incoming tickets have changed.</b>
                The latest batch looks different from the tickets the model learned from (flag rate
                {d['flag_rate_reference']:.0%} → {d['flag_rate_current']:.0%}), so the model was
                <b>automatically retrained and re-checked</b> (now version {dec.get('production_version', '-')}).</div>""",
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="card" style="background:#e8f5e9"><b>🟢 All normal.</b> Incoming tickets look like '
                        'the ones the model learned from; no action needed.</div>', unsafe_allow_html=True)

    with st.expander("For data scientists: model comparison and drift metrics"):
        if "error" not in info:
            st.markdown(f"Production model: **{MODEL_NAMES.get(info['selected_model'], info['selected_model'])}**, "
                        f"registry version {info.get('production_alias_version', '-')}, review threshold "
                        f"{info['decision_threshold']:.3f} ({info['threshold_policy']}). Test PR-AUC "
                        f"{info['test']['pr_auc']:.3f} (95% CI {info['test_pr_auc_95ci'][0]:.2f} to {info['test_pr_auc_95ci'][1]:.2f}).")
        comp = ARTIFACTS / "model_comparison.csv"
        if comp.exists():
            c = pd.read_csv(comp)
            c["model"] = c["model"].map(lambda n: MODEL_NAMES.get(n, n))
            c = c.rename(columns={"model": "Model", "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC",
                                  "recall": "Recall @0.5", "precision": "Precision @0.5"})
            st.dataframe(c[["Model", "PR-AUC", "ROC-AUC", "Recall @0.5", "Precision @0.5"]], hide_index=True,
                         width="stretch", column_config={"Model": st.column_config.TextColumn(width="large")})
        if drift.exists():
            st.markdown(f"Prediction PSI **{d['prediction_psi']}**, features drifted **{d['features_drifted']}/"
                        f"{d['features_checked']}**. Reasons: {'; '.join(dec.get('reasons', [])) or 'none'}.")
    st.caption(f"Service: {API_URL}")
