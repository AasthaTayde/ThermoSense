import time, collections, os, csv, json, random, socket, threading, requests
import numpy as np, pandas as pd, joblib, sklearn
from flask import Flask, request, jsonify

HTTP_PORT, DISCOVERY_PORT = 5000, 4210
MODERATE, HIGH = 0.4, 0.8
MODEL_PATH, META_PATH, TRAIN_CSV = "heat_model.joblib", "model_meta.json", "training_data.csv"
LIVE_PATH, LOG_PATH, CONTROL_PATH = "live.csv", "log.csv", "control.json"
CLOUD_URL = os.getenv("CLOUD_URL")
FEATS = ["skin", "hr", "amb", "rh", "hi", "skin_slope", "hr_slope"]

DEMO_PROFILES = {
    "Rest":        dict(amb=28.0, rh=50.0, skin=32.0, hr=72.0),
    "Exertion":    dict(amb=34.0, rh=60.0, skin=35.5, hr=120.0),
    "Heat stress": dict(amb=40.0, rh=65.0, skin=37.8, hr=150.0),
}

app = Flask(__name__)
hist = collections.defaultdict(lambda: collections.deque(maxlen=60))


def heat_index_c(t_c, rh):
    t = t_c * 9 / 5 + 32
    if t < 80:
        return t_c
    hi = (-42.379 + 2.04901523 * t + 10.14333127 * rh - 0.22475541 * t * rh
          - 0.00683783 * t * t - 0.05481717 * rh * rh + 0.00122874 * t * t * rh
          + 0.00085282 * t * rh * rh - 0.00000199 * t * t * rh * rh)
    return (hi - 32) * 5 / 9


def make_sim_data():
    rng = np.random.default_rng(1)
    N = 20000
    amb = rng.uniform(22, 46, N)
    rh = rng.uniform(25, 90, N)
    act = rng.uniform(0, 1, N)
    hr = np.clip(65 + 90 * act + (amb - 25) * 0.8 + rng.normal(0, 6, N), 50, 200)
    hi = np.array([heat_index_c(a, r) for a, r in zip(amb, rh)])
    core = (36.8 + 0.012 * (hr - 70) + 0.025 * np.clip(hi - 28, 0, None)
            + 0.8 * act * (hi > 30) + rng.normal(0, 0.2, N))
    skin = np.clip(31 + 0.15 * (amb - 25) + 0.012 * (hr - 70)
                   + 0.01 * np.clip(hi - 28, 0, None) + rng.normal(0, 0.5, N), 28, 39)
    load = np.clip((hi - 30) / 15, 0, 1) + act
    ss = rng.normal(0.05, 0.1, N) + 0.25 * np.clip(load - 1, 0, None)
    hs = rng.normal(0, 2, N) + 6 * np.clip(load - 1, 0, None)
    y = ((core >= 38.3) | ((core >= 37.8) & (ss > 0.25) & (hs > 4))).astype(int)
    df = pd.DataFrame(dict(zip(FEATS, [skin, hr, amb, rh, hi, ss, hs])))
    df["label"] = y
    return df


def train_model():
    from sklearn.ensemble import RandomForestClassifier
    if os.path.exists(TRAIN_CSV):
        df = pd.read_csv(TRAIN_CSV)
        print("Training model from", TRAIN_CSV)
    else:
        df = make_sim_data()
        df.to_csv(TRAIN_CSV, index=False)
        print("Training model on simulated data (demo only), saved", TRAIN_CSV)
    m = RandomForestClassifier(n_estimators=150, max_depth=8, class_weight="balanced",
                               random_state=1).fit(df[FEATS], df["label"])
    joblib.dump(m, MODEL_PATH)
    with open(META_PATH, "w") as fh:
        json.dump({"sklearn": sklearn.__version__}, fh)
    return m


def load_or_train():
    try:
        with open(META_PATH) as fh:
            meta = json.load(fh)
        if meta.get("sklearn") == sklearn.__version__:
            m = joblib.load(MODEL_PATH)
            print("ML model loaded")
            return m
        print("scikit-learn version changed, retraining")
    except Exception:
        print("No valid saved model, training")
    return train_model()


model = load_or_train()


def init_csv(path, header):
    if not os.path.exists(path):
        with open(path, "w", newline="") as fh:
            csv.writer(fh).writerow(header)


init_csv(LIVE_PATH, ["ts", "device", "amb", "rh", "skin", "hr", "leads_off", "hi", "risk", "level", "buzzer"])
init_csv(LOG_PATH, ["ts", "device", "skin", "hr", "amb", "rh", "hi", "skin_slope", "hr_slope", "risk", "level"])


def append(path, row):
    with open(path, "a", newline="") as fh:
        csv.writer(fh).writerow(row)


def read_control():
    try:
        with open(CONTROL_PATH) as fh:
            c = json.load(fh)
    except Exception:
        c = {}
    demo = c.get("demo") if c.get("demo") in DEMO_PROFILES else None
    bz = c.get("buzzer") if c.get("buzzer") in ("Auto", "Muted", "Test") else "Auto"
    return demo, bz


def buzzer_command(mode, level):
    if mode == "Muted":
        return "off"
    if mode == "Test":
        return "continuous"
    return {"high": "fast", "moderate": "slow"}.get(level, "off")


def slope_per_min(points):
    if len(points) < 6:
        return 0.0
    t = np.array([p[0] for p in points])
    v = np.array([p[1] for p in points])
    if t[-1] - t[0] < 10:
        return 0.0
    return float(np.polyfit(t - t[0], v, 1)[0] * 60)


def make_features(dev, amb, rh, skin, hr):
    h = hist[dev]
    h.append((time.time(), skin, hr))
    hi = heat_index_c(amb, rh)
    return dict(skin=skin, hr=hr, amb=amb, rh=rh, hi=hi,
                skin_slope=slope_per_min([(x[0], x[1]) for x in h]),
                hr_slope=slope_per_min([(x[0], x[2]) for x in h]))


@app.get("/")
def home():
    return "Fog node running"


@app.post("/ingest")
def ingest():
    d = request.get_json(force=True)
    dev = d.get("device", "unknown")
    amb, rh, skin = d.get("ambient_c"), d.get("humidity"), d.get("skin_c")
    hr, leads_off = d.get("hr_bpm"), bool(d.get("leads_off"))
    now = time.time()
    demo, bz_mode = read_control()

    if demo:
        p = DEMO_PROFILES[demo]
        amb = round(p["amb"] + random.uniform(-0.3, 0.3), 1)
        rh = round(p["rh"] + random.uniform(-1, 1), 1)
        skin = round(p["skin"] + random.uniform(-0.1, 0.1), 2)
        hr = round(p["hr"] + random.uniform(-3, 3), 1)
        leads_off = False

    hi_live = heat_index_c(amb, rh) if amb is not None and rh is not None else None

    if amb is None or rh is None or skin is None or hr is None or leads_off:
        cmd = buzzer_command(bz_mode, "unknown")
        append(LIVE_PATH, [now, dev, amb, rh, skin, hr, leads_off,
                           None if hi_live is None else round(hi_live, 1), None, None, cmd])
        print(f"no-score: amb={amb} rh={rh} skin={skin} hr={hr} leads_off={leads_off} buzzer={cmd}")
        return jsonify(status="incomplete", risk=None, level="unknown", buzzer=cmd)

    f = make_features(dev, amb, rh, skin, hr)
    risk = float(model.predict_proba(pd.DataFrame([f])[FEATS])[0][1])
    level = "high" if risk >= HIGH else "moderate" if risk >= MODERATE else "low"
    cmd = buzzer_command(bz_mode, level)

    append(LIVE_PATH, [now, dev, amb, rh, skin, hr, leads_off, round(f["hi"], 1), round(risk, 3), level, cmd])
    if not demo:
        append(LOG_PATH, [now, dev, skin, hr, amb, rh, round(f["hi"], 1),
                          round(f["skin_slope"], 3), round(f["hr_slope"], 2), round(risk, 3), level])
    tag = f"[DEMO {demo}] " if demo else ""
    print(f"{tag}{dev} skin={skin} hr={hr} hi={f['hi']:.1f} risk={risk:.2f} {level} buzzer={cmd}")

    if CLOUD_URL and not demo:
        try:
            requests.post(CLOUD_URL, json=dict(d, risk=risk, level=level), timeout=2)
        except Exception as e:
            print("cloud fail:", e)
    return jsonify(status="ok", risk=round(risk, 3), level=level, buzzer=cmd)


def discovery_server():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("", DISCOVERY_PORT))
    print(f"Discovery listening on UDP {DISCOVERY_PORT}")
    while True:
        data, addr = s.recvfrom(256)
        if data.strip() == b"FOGNODE_DISCOVER":
            s.sendto(f"FOGNODE_HERE:{HTTP_PORT}".encode(), addr)


if __name__ == "__main__":
    threading.Thread(target=discovery_server, daemon=True).start()
    app.run(host="0.0.0.0", port=HTTP_PORT)