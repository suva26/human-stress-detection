# 🚀 How to Deploy — Human Stress Level Detection

Complete step-by-step guide to deploy your project live on the internet (FREE).

---

## ✅ OPTION 1 — Deploy on Render (RECOMMENDED — Easiest & Free)

Render gives you a free live URL like:
`https://human-stress-detection.onrender.com`

---

### STEP 1 — Create GitHub Account
Go to → https://github.com
Click **Sign Up** → create free account

---

### STEP 2 — Create New Repository on GitHub

1. Click the **+** button (top right) → **New repository**
2. Repository name: `human-stress-level-detection`
3. Set to **Public**
4. Click **Create repository**

---

### STEP 3 — Upload Your Project to GitHub

Open terminal / command prompt on your computer:

```bash
# Go into your project folder
cd stress-detection-project

# Initialize git
git init

# Add all files
git add .

# First commit
git commit -m "Human Stress Level Detection — ML Project"

# Connect to your GitHub repo (replace YOUR_USERNAME)
git remote add origin https://github.com/YOUR_USERNAME/human-stress-level-detection.git

# Push to GitHub
git push -u origin main
```

✅ Your code is now on GitHub!

---

### STEP 4 — Create Render Account

Go to → https://render.com
Click **Get Started for Free**
Sign up with your **GitHub account** (easiest)

---

### STEP 5 — Deploy on Render

1. Click **New +** → **Web Service**
2. Click **Connect a repository**
3. Select your `human-stress-level-detection` repo
4. Fill in these settings:

```
Name:            human-stress-detection
Region:          Singapore (closest to India)
Branch:          main
Runtime:         Python 3
Build Command:   pip install -r requirements.txt
Start Command:   gunicorn app:app
Instance Type:   Free
```

5. Click **Create Web Service**

---

### STEP 6 — Wait for Deployment

Render will:
```
→ Download your code from GitHub       (30 sec)
→ Install all requirements.txt         (2-3 min)
→ Start gunicorn server               (30 sec)
→ Auto-train the model on first boot  (2-3 min)
→ Your app goes LIVE                  ✅
```

Total time: **5-7 minutes**

---

### STEP 7 — Get Your Live URL

Render gives you a URL like:
```
https://human-stress-detection-xxxx.onrender.com
```

**Share this link in your resume, GitHub, and college submission! 🎉**

---

### ⚠️ Important Notes for Render Free Tier:

```
❗ Free tier sleeps after 15 min of inactivity
   → First visit after sleep takes ~30 seconds to wake up
   → This is normal for free hosting

❗ On wake-up, model loads from pkl file (fast)
   → No retraining needed after first boot

❗ 512MB RAM on free tier
   → Enough for our model
```

---

## ✅ OPTION 2 — Deploy on Railway (Also Free & Fast)

Railway is faster to set up than Render.

### Steps:

1. Go to → https://railway.app
2. Click **Start a New Project**
3. Click **Deploy from GitHub repo**
4. Select your repo
5. Railway auto-detects Python and deploys!

```
No extra settings needed.
Railway reads your Procfile automatically.
```

You get a URL like: `https://human-stress-detection.up.railway.app`

**Free tier:** $5 credit/month (enough for a project demo)

---

## ✅ OPTION 3 — Deploy on PythonAnywhere (Best for Beginners)

PythonAnywhere is the easiest — no GitHub needed!

### Steps:

1. Go to → https://www.pythonanywhere.com
2. Create free account
3. Go to **Files** tab → Upload your ZIP file
4. Go to **Bash console** → unzip and install:

```bash
unzip human-stress-level-detection.zip
cd stress-detection-project
pip install -r requirements.txt --user
python train_model.py
```

5. Go to **Web** tab → **Add a new web app**
6. Choose **Flask** → point to your `app.py`
7. Click **Reload**

You get: `https://YOUR_USERNAME.pythonanywhere.com`

---

## 📁 Files Needed for Deployment (Already in Your Project)

```
✅ app.py              — Flask app (auto-trains model if pkl missing)
✅ requirements.txt    — all Python packages
✅ Procfile            — tells server how to start: "gunicorn app:app"
✅ runtime.txt         — specifies Python 3.11
✅ models/             — pre-trained model (saves re-training time)
✅ templates/          — all HTML pages
✅ static/             — CSS and JS files
```

---

## 🔄 How to Update Your Deployed App

Every time you change code:

```bash
git add .
git commit -m "Updated: describe what you changed"
git push
```

Render/Railway will **automatically redeploy** within 2-3 minutes! ✅

---

## 📝 What to Write on Your Resume

```
Human Stress Level Detection
• Built a full-stack ML web app using Python, Flask, and scikit-learn
• Trained Random Forest Classifier on 500,000 physiological samples (99.84% accuracy)
• Deployed live on Render: https://YOUR-URL.onrender.com
• GitHub: https://github.com/YOUR_USERNAME/human-stress-level-detection
• Tech Stack: Python, Flask, scikit-learn, NumPy, Pandas, HTML/CSS/JS
```

---

## 🗂️ What to Write on GitHub README

Your README.md already has:
✅ Project description
✅ Accuracy badge (99.84%)
✅ Tech stack badges
✅ Setup instructions
✅ API documentation
✅ Feature table

Just add your live URL at the top:
```markdown
## 🌐 Live Demo
👉 https://human-stress-detection.onrender.com
```

---

## ❓ Common Problems & Fixes

```
Problem: App crashes on Render
Fix: Check Build Logs → most common issue is missing package in requirements.txt

Problem: "No module named flask"
Fix: Make sure requirements.txt has flask>=2.3.0

Problem: Model takes too long to train on server
Fix: The pkl file is included — it loads in 1 second, no retraining needed

Problem: App sleeping on Render free tier
Fix: Normal behavior — use UptimeRobot.com (free) to ping app every 5 min

Problem: Git push rejected
Fix: git pull origin main --rebase → then git push again
```

---

## 🏆 Final Checklist Before Submission

- [ ] Code pushed to GitHub ✅
- [ ] GitHub repo is PUBLIC ✅
- [ ] App deployed and live URL works ✅
- [ ] All 4 pages load (Home, Detect, Model, Results) ✅
- [ ] Analyze button gives predictions ✅
- [ ] Live URL added to GitHub README ✅
- [ ] Live URL added to resume ✅
- [ ] GitHub link added to resume ✅
