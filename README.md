# 🧠 Human Stress Level Detection

> A machine learning web application that detects human stress levels (Low / Medium / High) from physiological readings using a **Random Forest Classifier** trained on **500,000 samples**.

![Python](https://img.shields.io/badge/Python-3.8+-blue?style=flat-square&logo=python)
![Flask](https://img.shields.io/badge/Flask-2.3+-black?style=flat-square&logo=flask)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?style=flat-square&logo=scikit-learn)
![Accuracy](https://img.shields.io/badge/Accuracy-99.84%25-brightgreen?style=flat-square)

---

## 📸 Features

- **Real-time stress detection** from 9 physiological biomarkers
- **Random Forest Classifier** — 150 trees, max depth 12, class-balanced
- **99.84% test accuracy** on 100,000 held-out samples
- **4-page web app** — Home, Detect, Model Info, Results Dashboard
- **Session history** tracking with prediction distribution charts
- **Clinical recommendations** tailored to each stress level
- **REST API** endpoint for programmatic predictions

---

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/YOUR_USERNAME/human-stress-level-detection.git
cd human-stress-level-detection
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the Model
```bash
python train_model.py
```
This generates `models/stress_model.pkl` by training on 500,000 samples (~30–60 seconds).

### 4. Run the App
```bash
python app.py
```

### 5. Open Browser
```
http://localhost:5000
```

---

## 📁 Project Structure

```
human-stress-level-detection/
├── app.py                        # Flask application (routes + API)
├── train_model.py                # Model training script
├── requirements.txt              # Python dependencies
│
├── models/
│   ├── stress_model.pkl          # Trained Random Forest model
│   └── model_meta.json           # Model metadata (accuracy, importances)
│
├── data/
│   └── stress_dataset_sample.csv # 5,000 sample rows for reference
│
├── templates/
│   ├── base.html                 # Base layout with nav & footer
│   ├── index.html                # Home page
│   ├── detect.html               # Detection page (main tool)
│   ├── model_info.html           # Model information page
│   └── results.html              # Results dashboard
│
└── static/
    ├── css/style.css             # Global stylesheet
    └── js/main.js                # Frontend utilities
```

---

## 🔬 Model Details

| Parameter         | Value             |
|-------------------|-------------------|
| Algorithm         | Random Forest     |
| n_estimators      | 150               |
| max_depth         | 12                |
| class_weight      | balanced          |
| Training samples  | 400,000           |
| Test samples      | 100,000           |
| Test Accuracy     | **99.84%**        |
| Preprocessing     | StandardScaler    |

### Input Features (9)

| Feature           | Unit      | Low   | Medium | High  |
|-------------------|-----------|-------|--------|-------|
| Heart Rate        | BPM       | ~68   | ~83    | ~99   |
| Skin Conductance  | µS        | ~2.0  | ~4.5   | ~7.5  |
| Cortisol Level    | µg/dL     | ~10   | ~18    | ~28   |
| Sleep Hours       | hrs/night | ~7.5  | ~6.1   | ~4.7  |
| Breathing Rate    | br/min    | ~14   | ~18    | ~23   |
| Blood Pressure    | mmHg      | ~115  | ~128   | ~146  |
| Body Temperature  | °C        | ~36.6 | ~36.9  | ~37.2 |
| Activity Level    | 0–10      | ~7.0  | ~4.0   | ~2.0  |
| Mood Score        | 0–10      | ~8.0  | ~5.0   | ~2.5  |

### Feature Importance (Top 3)
1. **Cortisol Level** — 34.09%
2. **Mood Score** — 24.45%
3. **Skin Conductance** — 22.80%

---

## 🌐 API Usage

### POST `/api/predict`

**Request:**
```json
{
  "heart_rate": 95,
  "skin_conductance": 6.5,
  "cortisol_level": 25,
  "sleep_hours": 5.0,
  "breathing_rate": 20,
  "blood_pressure": 140,
  "body_temp": 37.1,
  "activity_level": 3,
  "mood_score": 3
}
```

**Response:**
```json
{
  "label": "High",
  "confidence": 97.3,
  "probabilities": {
    "Low": 0.01,
    "Medium": 0.02,
    "High": 0.97
  }
}
```

---

## 🛠 Tech Stack

- **Backend**: Python, Flask
- **ML**: scikit-learn (RandomForestClassifier, StandardScaler)
- **Data**: NumPy, Pandas
- **Frontend**: HTML5, CSS3, Vanilla JavaScript
- **Fonts**: Google Fonts (Outfit, Space Mono)

---

## ⚠️ Disclaimer

This project is for **educational and demonstration purposes only**. It is **not a medical device** and should not be used as a substitute for professional medical advice, diagnosis, or treatment.

---

## 📄 License

MIT License — feel free to use, modify, and distribute.

---

*Built as a final year ML project — Human Stress Level Detection using Random Forest Classification*
