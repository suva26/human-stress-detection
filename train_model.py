"""
Human Stress Level Detection
Train & Save Random Forest Model — 500,000 samples
Run this ONCE before starting the Flask app.
"""

import numpy as np
import pandas as pd
import pickle, json, time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report

print("=" * 55)
print("  Human Stress Level Detection — Model Training")
print("=" * 55)

np.random.seed(42)
N = 500000
print(f"\n[1/4] Generating {N:,} training samples...")

labels = np.random.choice(['Low','Medium','High'], size=N, p=[0.40, 0.35, 0.25])

def make_feature(lbl, lm, mm, hm, std, lo, hi):
    out = np.where(lbl=='Low',    np.random.normal(lm, std, N),
          np.where(lbl=='Medium', np.random.normal(mm, std, N),
                                  np.random.normal(hm, std, N)))
    return np.round(np.clip(out, lo, hi), 2)

df = pd.DataFrame({
    'heart_rate':       make_feature(labels, 68,  83,  99,  7,   40,  160),
    'skin_conductance': make_feature(labels, 2.0, 4.5, 7.5, 1.0, 0.1, 15),
    'cortisol_level':   make_feature(labels, 10,  18,  28,  3,   2,   45),
    'sleep_hours':      make_feature(labels, 7.5, 6.1, 4.7, 0.9, 1,   12),
    'breathing_rate':   make_feature(labels, 14,  18,  23,  2,   8,   35),
    'blood_pressure':   make_feature(labels, 115, 128, 146, 9,   80,  200),
    'body_temp':        make_feature(labels, 36.6,36.9,37.2,0.3, 35,  40),
    'activity_level':   make_feature(labels, 7.0, 4.0, 2.0, 1.5, 0,   10),
    'mood_score':       make_feature(labels, 8.0, 5.0, 2.5, 1.0, 1,   10),
    'stress_level':     labels
})

df.sample(5000, random_state=42).to_csv('data/stress_dataset_sample.csv', index=False)
print(f"    Dataset shape : {df.shape}")
print(f"    Class counts  : {dict(df['stress_level'].value_counts())}")

print("\n[2/4] Preprocessing...")
le = LabelEncoder()
df['stress_encoded'] = le.fit_transform(df['stress_level'])
X = df.drop(['stress_level', 'stress_encoded'], axis=1)
y = df['stress_encoded']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)
print(f"    Train: {len(X_train):,}  |  Test: {len(X_test):,}")

print("\n[3/4] Training Random Forest (this takes ~30-60s)...")
t0 = time.time()
rf = RandomForestClassifier(
    n_estimators=150, max_depth=12, n_jobs=-1,
    random_state=42, class_weight='balanced',
    min_samples_split=5, min_samples_leaf=2
)
rf.fit(X_train_sc, y_train)
elapsed = time.time() - t0
print(f"    Done in {elapsed:.1f}s")

print("\n[4/4] Evaluating & saving...")
y_pred = rf.predict(X_test_sc)
acc    = accuracy_score(y_test, y_pred)
print(f"\n    Test Accuracy: {acc*100:.4f}%")
print("\n" + classification_report(y_test, y_pred, target_names=le.classes_))

importances = {k: round(float(v), 6) for k, v in zip(X.columns, rf.feature_importances_)}
meta = {
    'accuracy':      round(acc * 100, 4),
    'n_samples':     N,
    'n_train':       len(X_train),
    'n_test':        len(X_test),
    'n_trees':       150,
    'max_depth':     12,
    'features':      list(X.columns),
    'classes':       list(le.classes_),
    'importances':   importances,
    'scaler_mean':   [round(v, 6) for v in scaler.mean_],
    'scaler_std':    [round(v, 6) for v in scaler.scale_],
    'training_time': round(elapsed, 1)
}

with open('models/model_meta.json', 'w') as f:
    json.dump(meta, f, indent=2)
with open('models/stress_model.pkl', 'wb') as f:
    pickle.dump({'model': rf, 'scaler': scaler, 'encoder': le, 'meta': meta}, f)

print("=" * 55)
print(f"  Model saved to models/stress_model.pkl")
print(f"  Accuracy: {acc*100:.4f}%")
print(f"  Now run: python app.py")
print("=" * 55)
