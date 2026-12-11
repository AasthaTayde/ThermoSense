import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

rng = np.random.default_rng(1)
N = 20000

amb = rng.uniform(22, 46, N)
rh = rng.uniform(25, 90, N)
activity = rng.uniform(0, 1, N)                 # 0 rest .. 1 hard work
hr = 65 + 90*activity + (amb-25)*0.8 + rng.normal(0, 6, N)
hr = np.clip(hr, 50, 200)

t = amb*9/5 + 32
hi_f = (-42.379 + 2.04901523*t + 10.14333127*rh - 0.22475541*t*rh
        - 0.00683783*t*t - 0.05481717*rh*rh + 0.00122874*t*t*rh
        + 0.00085282*t*rh*rh - 0.00000199*t*t*rh*rh)
hi = np.where(t < 80, amb, (hi_f-32)*5/9)

core = 36.8 + 0.012*(hr-70) + 0.025*np.clip(hi-28, 0, None) + 0.8*activity*(hi > 30) + rng.normal(0, 0.2, N)
skin = 31 + 0.15*(amb-25) + 0.012*(hr-70) + 0.01*np.clip(hi-28, 0, None) + rng.normal(0, 0.5, N)
skin = np.clip(skin, 28, 39)

heat_load = np.clip((hi-30)/15, 0, 1) + activity
skin_slope = rng.normal(0.05, 0.1, N) + 0.25*np.clip(heat_load-1, 0, None)
hr_slope = rng.normal(0, 2, N) + 6*np.clip(heat_load-1, 0, None)

label = ((core >= 38.3) | ((core >= 37.8) & (skin_slope > 0.25) & (hr_slope > 4))).astype(int)

df = pd.DataFrame(dict(skin=skin, hr=hr, amb=amb, rh=rh, hi=hi,
                       skin_slope=skin_slope, hr_slope=hr_slope, label=label))
print("positive rate:", df.label.mean().round(3))

X, y = df.drop(columns="label"), df["label"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=1)
clf = RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=1)
clf.fit(Xtr, ytr)
print(classification_report(yte, clf.predict(Xte)))
joblib.dump(clf, "heat_model.joblib")