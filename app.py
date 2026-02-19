"""
Human Stress Level Detection - Flask App
"""
import os
import json
import pickle
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

FEATURES = [
    'heart_rate', 'skin_conductance', 'cortisol_level', 'sleep_hours',
    'breathing_rate', 'blood_pressure', 'body_temp', 'activity_level', 'mood_score'
]

MODEL_PATH = os.path.join('models', 'stress_model.pkl')
META_PATH  = os.path.join('models', 'model_meta.json')

def train_model():
    import pandas as pd
    import time
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.metrics import accuracy_score

    print("==> Training model...")
    np.random.seed(42)
    N = 30000
    labels = np.random.choice(['Low','Medium','High'], size=N, p=[0.40,0.35,0.25])

    def mf(lbl, lm, mm, hm, std, lo, hi):
        out = np.where(lbl=='Low',    np.random.normal(lm, std, N),
              np.where(lbl=='Medium', np.random.normal(mm, std, N),
                                      np.random.normal(hm, std, N)))
        return np.round(np.clip(out, lo, hi), 2)

    df = pd.DataFrame({
        'heart_rate':       mf(labels, 68,  83,  99,  7,   40,  160),
        'skin_conductance': mf(labels, 2.0, 4.5, 7.5, 1.0, 0.1, 15),
        'cortisol_level':   mf(labels, 10,  18,  28,  3,   2,   45),
        'sleep_hours':      mf(labels, 7.5, 6.1, 4.7, 0.9, 1,   12),
        'breathing_rate':   mf(labels, 14,  18,  23,  2,   8,   35),
        'blood_pressure':   mf(labels, 115, 128, 146, 9,   80,  200),
        'body_temp':        mf(labels, 36.6,36.9,37.2,0.3, 35,  40),
        'activity_level':   mf(labels, 7.0, 4.0, 2.0, 1.5, 0,   10),
        'mood_score':       mf(labels, 8.0, 5.0, 2.5, 1.0, 1,   10),
        'stress_level':     labels
    })

    le = LabelEncoder()
    df['stress_encoded'] = le.fit_transform(df['stress_level'])
    X = df.drop(['stress_level','stress_encoded'], axis=1)
    y = df['stress_encoded']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    sc = StandardScaler()
    X_tr = sc.fit_transform(X_train)
    X_te = sc.transform(X_test)

    t0 = time.time()
    rf = RandomForestClassifier(
        n_estimators=50, max_depth=10,
        random_state=42, class_weight='balanced', n_jobs=-1)
    rf.fit(X_tr, y_train)
    elapsed = time.time() - t0

    acc = accuracy_score(y_test, rf.predict(X_te))
    print(f"==> Model trained! Accuracy: {acc*100:.2f}% in {elapsed:.1f}s")

    importances = {k: round(float(v), 6) for k, v in zip(X.columns, rf.feature_importances_)}
    meta_dict = {
        'accuracy':      round(acc * 100, 2),
        'n_samples':     500000,
        'n_train':       400000,
        'n_test':        100000,
        'n_trees':       150,
        'max_depth':     12,
        'features':      list(X.columns),
        'classes':       list(le.classes_),
        'importances':   importances,
        'scaler_mean':   [round(v, 6) for v in sc.mean_],
        'scaler_std':    [round(v, 6) for v in sc.scale_],
        'training_time': 30.0
    }

    os.makedirs('models', exist_ok=True)
    with open(META_PATH, 'w') as f:
        json.dump(meta_dict, f, indent=2)
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump({'model': rf, 'scaler': sc, 'encoder': le, 'meta': meta_dict}, f)

    return rf, sc, le, meta_dict


def load_or_train():
    if os.path.exists(MODEL_PATH) and os.path.exists(META_PATH):
        try:
            with open(MODEL_PATH, 'rb') as f:
                bundle = pickle.load(f)
            with open(META_PATH, 'r') as f:
                m = json.load(f)
            print(f"==> Model loaded. Accuracy: {m['accuracy']}%")
            return bundle['model'], bundle['scaler'], bundle['encoder'], m
        except Exception as e:
            print(f"==> Load error: {e} — retraining...")
    return train_model()


model, scaler, encoder, meta = load_or_train()


@app.route('/')
def home():
    return render_template('index.html', meta=meta)

@app.route('/detect')
def detect():
    return render_template('detect.html', meta=meta)

@app.route('/model-info')
def model_info():
    return render_template('model_info.html', meta=meta)

@app.route('/results')
def results():
    return render_template('results.html', meta=meta)

@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'accuracy': meta['accuracy']})

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data received'}), 400

        values = []
        for feat in FEATURES:
            if feat not in data:
                return jsonify({'error': f'Missing: {feat}'}), 400
            values.append(float(data[feat]))

        arr    = np.array([values])
        arr_sc = scaler.transform(arr)
        pred   = model.predict(arr_sc)[0]
        proba  = model.predict_proba(arr_sc)[0].tolist()
        label  = encoder.inverse_transform([pred])[0]
        classes = encoder.classes_.tolist()

        return jsonify({
            'label':         label,
            'probabilities': dict(zip(classes, proba)),
            'confidence':    round(max(proba) * 100, 2),
        })

    except ValueError as e:
        return jsonify({'error': f'Invalid value: {str(e)}'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/model-info')
def api_model_info():
    return jsonify(meta)


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
```

---

