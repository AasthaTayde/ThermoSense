
import numpy as np, pandas as pd, joblib, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, learning_curve, StratifiedKFold
from sklearn.metrics import (roc_curve, auc, precision_recall_curve, average_precision_score,
                             ConfusionMatrixDisplay, classification_report)
from sklearn.calibration import calibration_curve

os.makedirs("output", exist_ok=True)
rng = np.random.default_rng(1); N = 20000
amb = rng.uniform(22, 46, N); rh = rng.uniform(25, 90, N); act = rng.uniform(0, 1, N)
hr = np.clip(65 + 90*act + (amb-25)*0.8 + rng.normal(0, 6, N), 50, 200)
t = amb*9/5 + 32
hi_f = (-42.379 + 2.04901523*t + 10.14333127*rh - 0.22475541*t*rh - 0.00683783*t*t
        - 0.05481717*rh*rh + 0.00122874*t*t*rh + 0.00085282*t*rh*rh - 0.00000199*t*t*rh*rh)
hi = np.where(t < 80, amb, (hi_f-32)*5/9)
core = 36.8 + 0.012*(hr-70) + 0.025*np.clip(hi-28, 0, None) + 0.8*act*(hi > 30) + rng.normal(0, 0.2, N)
skin = np.clip(31 + 0.15*(amb-25) + 0.012*(hr-70) + 0.01*np.clip(hi-28, 0, None) + rng.normal(0, 0.5, N), 28, 39)
load = np.clip((hi-30)/15, 0, 1) + act
ss = rng.normal(0.05, 0.1, N) + 0.25*np.clip(load-1, 0, None)
hs = rng.normal(0, 2, N) + 6*np.clip(load-1, 0, None)
y = ((core >= 38.3) | ((core >= 37.8) & (ss > 0.25) & (hs > 4))).astype(int)
X = pd.DataFrame(dict(skin=skin, hr=hr, amb=amb, rh=rh, hi=hi, skin_slope=ss, hr_slope=hs))
X.assign(label=y).to_csv("output/training_data.csv", index=False)

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=1)
clf = RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=1).fit(Xtr, ytr)
joblib.dump(clf, "output/heat_model.joblib")
p = clf.predict_proba(Xte)[:, 1]; pred = (p >= 0.5).astype(int)
print(classification_report(yte, pred))

fig, ax = plt.subplots(2, 3, figsize=(16, 9))
fpr, tpr, _ = roc_curve(yte, p)
ax[0,0].plot(fpr, tpr, label=f"AUC={auc(fpr,tpr):.3f}"); ax[0,0].plot([0,1],[0,1],"--",c="gray")
ax[0,0].set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate"); ax[0,0].legend()
pr, rc, _ = precision_recall_curve(yte, p)
ax[0,1].plot(rc, pr, label=f"AP={average_precision_score(yte,p):.3f}")
ax[0,1].set(title="Precision-recall curve", xlabel="Recall", ylabel="Precision"); ax[0,1].legend()
ConfusionMatrixDisplay.from_predictions(yte, pred, ax=ax[0,2], colorbar=False, display_labels=["Normal","Strain"])
ax[0,2].set_title("Confusion matrix (thr 0.5)")
sizes, trs, vas = learning_curve(RandomForestClassifier(n_estimators=100, max_depth=8, class_weight="balanced", random_state=1),
    X, y, cv=StratifiedKFold(5, shuffle=True, random_state=1), train_sizes=np.linspace(0.1, 1, 6), scoring="f1", n_jobs=-1)
ax[1,0].plot(sizes, trs.mean(1), "o-", label="Train F1"); ax[1,0].plot(sizes, vas.mean(1), "o-", label="CV F1")
ax[1,0].fill_between(sizes, vas.mean(1)-vas.std(1), vas.mean(1)+vas.std(1), alpha=.2)
ax[1,0].set(title="Learning curve", xlabel="Training samples", ylabel="F1"); ax[1,0].legend()
fp, mp = calibration_curve(yte, p, n_bins=10)
ax[1,1].plot(mp, fp, "o-", label="Model"); ax[1,1].plot([0,1],[0,1],"--",c="gray", label="Perfect")
ax[1,1].set(title="Calibration curve", xlabel="Predicted risk", ylabel="Observed fraction"); ax[1,1].legend()
imp = pd.Series(clf.feature_importances_, index=X.columns).sort_values()
ax[1,2].barh(imp.index, imp.values); ax[1,2].set_title("Feature importance")
plt.tight_layout(); plt.savefig("output/ml_curves.png", dpi=130)
