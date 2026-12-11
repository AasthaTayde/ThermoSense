import streamlit as st, pandas as pd, time, json

st.set_page_config(page_title="Heat Risk Monitor", layout="wide")
st.title("Heat strain monitor")

DEMO_OPTS = ["Off", "Rest", "Exertion", "Heat stress"]
BUZ_OPTS = ["Auto", "Muted", "Test"]


def read_control():
    try:
        with open("control.json") as fh:
            c = json.load(fh)
    except Exception:
        c = {}
    d = c.get("demo") if c.get("demo") in DEMO_OPTS else "Off"
    b = c.get("buzzer") if c.get("buzzer") in BUZ_OPTS else "Auto"
    return d, b


def write_control(demo, buz):
    with open("control.json", "w") as fh:
        json.dump({"demo": None if demo == "Off" else demo, "buzzer": buz}, fh)


cur_demo, cur_buz = read_control()
with st.sidebar:
    st.header("Controls")
    demo = st.radio("Demo scenario", DEMO_OPTS, index=DEMO_OPTS.index(cur_demo),
                    help="Replaces sensor values with simulated ones. Not saved to log.csv.")
    buz = st.radio("Buzzer", BUZ_OPTS, index=BUZ_OPTS.index(cur_buz),
                   help="Auto: slow beep = moderate, fast beep = high. Muted: off. Test: continuous on.")
    write_control(demo, buz)

box = st.empty()


def fmt(v, f, unit=""):
    return "–" if pd.isna(v) else f"{v:{f}}{unit}"


def load(path):
    try:
        return pd.read_csv(path).tail(300).reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


while True:
    live = load("live.csv")
    with box.container():
        if demo != "Off":
            st.info(f"DEMO MODE: simulated '{demo}' values. Not real sensor data.")
        if live.empty:
            st.info("Waiting for data from the ESP32...")
        else:
            last = live.iloc[-1]
            age = time.time() - last["ts"]
            c = st.columns(6)
            c[0].metric("Ambient", fmt(last["amb"], ".1f", " °C"))
            c[1].metric("Humidity", fmt(last["rh"], ".0f", " %"))
            c[2].metric("Skin temp", fmt(last["skin"], ".2f", " °C"))
            c[3].metric("Heat index", fmt(last["hi"], ".1f", " °C"))
            c[4].metric("Heart rate", "no ECG" if pd.isna(last["hr"]) else f"{last['hr']:.0f} bpm")
            bz = last["buzzer"] if "buzzer" in live.columns and pd.notna(last["buzzer"]) else "off"
            c[5].metric("Buzzer", f"{bz}  ({buz})")
            st.caption(f"Last update {age:.0f} s ago" + ("  (device offline?)" if age > 15 else ""))

            if pd.notna(last["risk"]):
                msg = f"{str(last['level']).upper()} heat-strain risk ({last['risk']:.2f})"
                (st.error if last["level"] == "high"
                 else st.warning if last["level"] == "moderate" else st.success)(msg)
            else:
                st.warning("No risk score: ECG leads off or heart rate unavailable")

            st.subheader("Environment and skin temperature")
            st.line_chart(live[["amb", "skin", "hi"]])
            sc = live.dropna(subset=["risk"]).reset_index(drop=True)
            if not sc.empty:
                st.subheader("Risk and heart rate")
                st.line_chart(sc[["risk"]])
                st.line_chart(sc[["hr"]])
    time.sleep(2)