"""EdgeSentinel analyst dashboard.

Run:  streamlit run dashboard/app.py      (expects the API at EDGESENTINEL_API, default http://localhost:8000)
"""
from __future__ import annotations

import os
from pathlib import Path

import altair as alt
import httpx
import pandas as pd
import streamlit as st

API = os.environ.get("EDGESENTINEL_API", "http://localhost:8000")
REPORTS = Path(__file__).resolve().parents[1] / "reports"

# Status colors (reference palette); severity always ships with an icon + label too.
SEVERITY = {
    "high": {"color": "#dc3c3d", "icon": "⛔", "label": "High: classifier + device anomaly"},
    "medium": {"color": "#f18a59", "icon": "▲", "label": "Medium: classifier only"},
    "low": {"color": "#fbb315", "icon": "●", "label": "Low: device anomaly only"},
}
SERIES_1 = "#257de0"

st.set_page_config(page_title="EdgeSentinel", page_icon="🛡️", layout="wide")


@st.cache_resource
def client() -> httpx.Client:
    return httpx.Client(base_url=API, timeout=10)


def get(path: str, **params):
    try:
        r = client().get(path, params=params)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPError as e:
        st.error(f"Cannot reach the EdgeSentinel API at {API}: {e}")
        st.stop()


def sev_badge(s: str | None) -> str:
    return f"{SEVERITY[s]['icon']} {s}" if s in SEVERITY else "—"


def pretty_class(c: str | None) -> str:
    return "—" if not c else c.replace("gafgyt_", "Gafgyt ").replace("mirai_", "Mirai ")


# --------------------------------------------------------------------------- header
health = get("/health")
st.title("🛡️ EdgeSentinel")
mq = health.get("mqtt") or {}
st.caption(
    f"API {API} · {health['features']} features · {len(health['device_profiles'])} device profiles · "
    f"calibrated: {'yes' if health['calibrated'] else 'no'} · "
    f"device anomaly layer: {'on' if health.get('anomaly_layer') else 'off'} · "
    f"MQTT: {'connected to ' + mq['broker'] if mq.get('connected') else 'not connected'}"
)

live, devices_tab, detail, reports_tab = st.tabs(["Live alerts", "Devices", "Investigate alert", "Model reports"])


# --------------------------------------------------------------------------- live
@st.fragment(run_every="2s")
def live_view():
    stats = get("/stats")
    alerts = get("/alerts", limit=500)
    by_sev = stats["alerts_by_severity"]
    m = stats.get("mqtt") or {}

    c = st.columns(5)
    c[0].metric("Flows scored", f"{stats['flows']:,}")
    c[1].metric("Alerts", f"{stats['alerts']:,}",
                help="Every flow the classifier or the device's behavioural profile flagged")
    c[2].metric(f"{SEVERITY['high']['icon']} High severity", f"{by_sev.get('high', 0):,}")
    c[3].metric("Alert rate", f"{stats['alerts'] / stats['flows']:.1%}" if stats["flows"] else "—")
    c[4].metric("MQTT latency p95", f"{m['latency_ms_p95']:.0f} ms" if m.get("latency_ms_p95") else "—",
                help="Publish → scored, measured on every flow")

    if not alerts:
        st.info("No alerts yet. Start the replayer: `python -m edgesentinel.stream.replay --rate 300`")
        return
    df = pd.DataFrame(alerts)
    df["time"] = pd.to_datetime(df["ts"], unit="s")
    df["severity_label"] = df["severity"].map(lambda s: SEVERITY[s]["label"])

    st.subheader("Alerts over time")
    bucket = df.set_index("time").groupby("severity_label").resample("5s").size().rename("alerts").reset_index()
    order = [SEVERITY[s]["label"] for s in ("high", "medium", "low")]
    chart = (
        alt.Chart(bucket)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, stroke="white", strokeWidth=2)
        .encode(
            x=alt.X("time:T", title=None, axis=alt.Axis(grid=False, format="%H:%M:%S")),
            y=alt.Y("alerts:Q", title="Alerts per 5 s", stack=True, axis=alt.Axis(gridOpacity=0.3)),
            color=alt.Color("severity_label:N", title="Severity", sort=order,
                            scale=alt.Scale(domain=order, range=[SEVERITY[s]["color"] for s in ("high", "medium", "low")]),
                            legend=alt.Legend(orient="top")),
            order=alt.Order("severity_label:N", sort="ascending"),
            tooltip=[alt.Tooltip("time:T", format="%H:%M:%S"), alt.Tooltip("severity_label:N", title="Severity"),
                     alt.Tooltip("alerts:Q", title="Alerts")],
        )
        .properties(height=220)
    )
    st.altair_chart(chart, width="stretch")

    st.subheader("Latest alerts")
    view = pd.DataFrame({
        "id": df["id"],
        "time": df["time"].dt.strftime("%H:%M:%S"),
        "severity": df["severity"].map(sev_badge),
        "device": df["device"],
        "likely attack": df["attack_type"].map(pretty_class),
        "P(attack)": df["p_attack"].round(3),
        "anomaly ×threshold": df["anomaly_ratio"].round(2),
        "top reason": df["reasons"].map(lambda r: r[0]["description"] if r else "behaviour differs from this device's normal profile"),
        "feedback": df["feedback"].fillna(""),
    })
    st.dataframe(view.head(50), hide_index=True, width="stretch")


with live:
    live_view()


# --------------------------------------------------------------------------- devices
with devices_tab:
    devs = pd.DataFrame(get("/devices"))
    if devs.empty:
        st.info("No traffic seen yet.")
    else:
        devs["alert_rate"] = devs["alerts"] / devs["flows"].clip(lower=1)
        st.subheader("Alert rate per device")
        bars = (
            alt.Chart(devs)
            .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=SERIES_1, height=14)
            .encode(
                y=alt.Y("device:N", sort="-x", title=None),
                x=alt.X("alert_rate:Q", title="Share of flows that raised an alert", axis=alt.Axis(format="%", gridOpacity=0.3)),
                tooltip=["device", alt.Tooltip("flows:Q", format=","), alt.Tooltip("alerts:Q", format=","),
                         alt.Tooltip("high:Q", title="high severity", format=","),
                         alt.Tooltip("alert_rate:Q", format=".1%", title="alert rate")],
            )
            .properties(height=36 * len(devs))
        )
        st.altair_chart(bars, width="stretch")
        st.dataframe(devs.rename(columns={"marked_fp": "marked false positive"}).assign(
            last_seen=lambda d: pd.to_datetime(d["last_seen"], unit="s").dt.strftime("%H:%M:%S"),
            alert_rate=lambda d: (d["alert_rate"] * 100).round(1).astype(str) + "%"),
            hide_index=True, width="stretch")


# --------------------------------------------------------------------------- detail
with detail:
    recent = get("/alerts", limit=200)
    if not recent:
        st.info("No alerts to investigate yet.")
    else:
        options = {f"#{a['id']} · {sev_badge(a['severity'])} · {a['device']} · {pretty_class(a['attack_type'])}": a["id"]
                   for a in recent}
        pick = st.selectbox("Alert", list(options))
        a = get(f"/alerts/{options[pick]}")
        sev = SEVERITY[a["severity"]]
        st.markdown(f"### {sev['icon']} {sev['label']}")
        c = st.columns(4)
        c[0].metric("Device", a["device"])
        c[1].metric("P(attack), calibrated", f"{a['p_attack']:.3f}")
        c[2].metric("Anomaly vs device threshold",
                    f"{a['anomaly_ratio']:.2f}×" if health.get("anomaly_layer") else "layer off",
                    help="Above 1× means the flow is outside this device's learned normal behaviour")
        c[3].metric("Likely attack", pretty_class(a["attack_type"]),
                    help=None if a["type_confidence"] is None else f"type confidence {a['type_confidence']:.2f}")

        if a["reasons"]:
            st.subheader("Why the classifier flagged it")
            r = pd.DataFrame(a["reasons"])
            r["reason"] = r["description"].str.slice(0, 80)
            st.altair_chart(
                alt.Chart(r).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=SERIES_1, height=18)
                .encode(y=alt.Y("reason:N", sort="-x", title=None, axis=alt.Axis(labelLimit=420)),
                        x=alt.X("contribution:Q", title="Push toward 'attack' (SHAP, log-odds)", axis=alt.Axis(gridOpacity=0.3)),
                        tooltip=["feature", "description", alt.Tooltip("value:Q", format=".4g"),
                                 alt.Tooltip("typical_benign:Q", format=".4g", title="typical benign"),
                                 alt.Tooltip("contribution:Q", format=".2f")])
                .properties(height=60 * len(r)), width="stretch")
            for x in a["reasons"]:
                st.markdown(f"- **{x['description']}**: {x['value']:.4g} — typical benign for this device "
                            f"{x['typical_benign']:.4g} ({x['direction']})")
        else:
            st.info("The classifier did not flag this flow. It was raised because it falls outside this device's "
                    "learned normal behaviour (Isolation Forest profile).")

        st.subheader("Analyst feedback")
        fb_cols = st.columns([1, 1, 4])
        if fb_cols[0].button("✔ Confirm attack", width="stretch"):
            client().post(f"/alerts/{a['id']}/feedback", json={"label": "true_positive"}).raise_for_status()
            st.success("Marked as a true positive.")
        if fb_cols[1].button("✖ False positive", width="stretch"):
            client().post(f"/alerts/{a['id']}/feedback", json={"label": "false_positive"}).raise_for_status()
            st.success("Marked as a false positive.")
        if a.get("feedback"):
            fb_cols[2].caption(f"Current feedback: {a['feedback']}")
        if a.get("replay_label"):
            st.caption(f"Replay ground truth (demo only, never shown to the model): {pretty_class(a['replay_label'])}")


# --------------------------------------------------------------------------- reports
with reports_tab:
    names = {"Phase 1 · baselines": "phase1", "Phase 2 · device-aware": "phase2",
             "Phase 3 · explainability": "phase3", "Phase 4 · performance": "phase4"}
    choice = st.radio("Report", list(names), horizontal=True)
    f = REPORTS / names[choice] / "results.md"
    st.markdown(f.read_text() if f.exists() else f"_{f} has not been generated yet._")
