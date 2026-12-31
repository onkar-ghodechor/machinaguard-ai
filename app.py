from __future__ import annotations
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from src.simulator import generate_telemetry, FAULTS
from src.detector import train_detector, add_diagnostics

st.set_page_config(page_title="SentinelSense | Machine Health", page_icon="🛠️", layout="wide")

@st.cache_resource
def get_model():
    return train_detector()

st.title("🛠️ SentinelSense")
st.subheader("AI-Powered Industrial Machine Health Monitoring & Predictive Maintenance")
st.info("Software-only simulation: all readings are synthetic. No hardware or real industrial machine is connected.")

with st.sidebar:
    st.header("Simulation controls")
    mode = st.radio("Operating scenario", ["Normal operation", "Inject simulated fault"])
    fault = "None"
    if mode == "Inject simulated fault":
        fault = st.selectbox("Fault scenario", FAULTS)
    samples = st.slider("Number of samples", 60, 300, 180, 10)
    seed = st.number_input("Simulation seed", min_value=1, max_value=9999, value=7)
    st.caption("Change the seed to generate another synthetic run.")

raw = generate_telemetry(samples, fault=fault, seed=int(seed))
data = add_diagnostics(raw, get_model())
latest = data.iloc[-1]
score = int(latest["health_score"])
status = str(latest["status"])
anomalies = int(data["ai_anomaly"].sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Machine health score", f"{score}/100", "Illustrative score")
c2.metric("Current temperature", f'{latest["temperature_c"]:.1f} °C')
c3.metric("Vibration", f'{latest["vibration_mm_s"]:.2f} mm/s')
c4.metric("AI anomalies detected", f"{anomalies} / {len(data)}")

if status == "Critical":
    st.error("Critical simulated condition — inspect the trend and fault scenario.")
elif status in ("Warning", "AI anomaly"):
    st.warning(f"Attention: latest status is **{status}**. Review the telemetry.")
else:
    st.success("Latest simulated reading is within the demo's expected operating range.")

left, right = st.columns([1.6, 1])
with left:
    st.markdown("### Sensor trends")
    metric = st.selectbox("Choose a signal", ["temperature_c", "vibration_mm_s", "current_a", "rpm"])
    labels = {
        "temperature_c": ("Temperature", "°C"),
        "vibration_mm_s": ("Vibration", "mm/s"),
        "current_a": ("Current", "A"),
        "rpm": ("Motor speed", "RPM"),
    }
    label, unit = labels[metric]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=data["sample"], y=data[metric], mode="lines", name=label, line={"width": 2}))
    flagged = data[data["ai_anomaly"]]
    if not flagged.empty:
        fig.add_trace(go.Scatter(x=flagged["sample"], y=flagged[metric], mode="markers",
                                 name="AI anomaly", marker={"size": 8, "symbol": "x"}))
    fig.update_layout(height=360, xaxis_title="Sample", yaxis_title=unit,
                      margin={"l": 20, "r": 20, "t": 20, "b": 20}, legend={"orientation": "h"})
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.markdown("### Latest machine diagnostics")
    st.metric("Latest status", status)
    st.progress(score / 100, text=f"Demo health score: {score}%")
    if fault == "None":
        advice = "Continue monitoring. No fault has been injected in this scenario."
    else:
        advice = {
            "Overheating": "Check cooling airflow, lubrication and thermal load (simulated scenario).",
            "Excess vibration": "Inspect mounting, alignment and rotating-part balance (simulated scenario).",
            "Electrical overload": "Review load and electrical current behaviour (simulated scenario).",
            "Speed drop": "Review speed/load behaviour and possible mechanical resistance (simulated scenario).",
        }[fault]
    st.write("**Suggested investigation**")
    st.write(advice)
    st.caption("This is educational guidance generated from the selected simulation, not an actual diagnosis.")

st.markdown("### Telemetry and event log")
view = data.copy()
view["ai_anomaly"] = view["ai_anomaly"].map({True: "Yes", False: "No"})
st.dataframe(view.tail(20), use_container_width=True, hide_index=True)
csv_bytes = data.to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Download telemetry CSV", csv_bytes, "sentinelsense_telemetry.csv", "text/csv")

st.markdown("---")
st.caption("SentinelSense student portfolio project · Synthetic data only · Not for safety-critical or real maintenance use.")
