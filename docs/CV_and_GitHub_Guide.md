# CV Entry and GitHub Upload Guide

## Uploading to GitHub

### Step 1 — Create a new repository

1. Go to github.com and sign in
2. Click the + icon then New repository
3. Set the name to: reactor-safety-ai
4. Set description to: Two-phase AI safety system for nuclear reactors - predictive maintenance and LOCA accident timeline prediction
5. Set visibility to Public
6. Do not initialize with a README
7. Click Create repository

### Step 2 — Upload files

Option A — via the GitHub website:
1. Open the repository page
2. Click Add file > Upload files
3. Drag the entire project folder in (note: the notebook files are large, GitHub allows files up to 100MB)
4. Commit message: Initial commit
5. Click Commit changes

Option B — via terminal:
```bash
cd reactor-safety-ai
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/reactor-safety-ai.git
git push -u origin main
```

### Step 3 — Add topics

In your repository, click the gear icon next to About and add these topics:
machine-learning, predictive-maintenance, nuclear-safety, lstm, cnn, lightgbm, survival-analysis, rag, time-series, classification, python

### Step 4 — Pin the repository to your profile

Go to your GitHub profile, click Customize your pins, and select this repository.

---

## CV Entry (English)

**AI-Based Two-Phase Safety System for Nuclear Reactors**
Graduation Project | Machine Learning, Nuclear Safety

Designed a two-phase predictive system supporting reactor safety decisions. Phase 1 predicts Remaining Useful Life and failure probability for reactor pumps using LSTM regression, Random Forest classification, and Cox proportional hazards survival analysis, paired with a retrieval-based system that generates maintenance guidance from a fault knowledge base. Phase 2 combines an accident-type classifier (CNN + Bidirectional LSTM, 84.9% accuracy across 12 accident categories) with a time-to-event predictor that forecasts the countdown to seven escalating safety milestones during a simulated Loss-of-Coolant Accident using LightGBM quantile regression, validated with cross-scenario evaluation and achieving a mean absolute error of approximately 32 seconds for core uncovery prediction.

Skills: Python, Machine Learning, Time-Series Forecasting, LSTM, CNN, LightGBM, Survival Analysis, Feature Engineering, Retrieval-Augmented Generation, scikit-learn, TensorFlow

GitHub: github.com/YOUR_USERNAME/reactor-safety-ai

---

## CV Entry (Arabic)

نظام ذكاء اصطناعي ثنائي المرحلة لسلامة المفاعلات النووية
مشروع تخرج | تعلم آلي، سلامة نووية

تصميم نظام تنبؤي من مرحلتين لدعم قرارات سلامة المفاعل. المرحلة الأولى تتنبأ بالعمر التشغيلي المتبقي واحتمالية الفشل لمضخات المفاعل باستخدام نموذج LSTM وRandom Forest وتحليل البقاء Cox، بالإضافة إلى نظام استرجاع معرفي يقدم إرشادات صيانة من قاعدة معرفة بالأعطال. المرحلة الثانية تجمع بين مصنف لنوع الحادث (شبكة CNN مع Bidirectional LSTM، بدقة 84.9% عبر 12 نوع حادث) ونموذج يتنبأ بالوقت المتبقي لسبعة أحداث سلامة متصاعدة أثناء حادث فقدان سائل التبريد المحاكى باستخدام LightGBM، مع تحقق عبر سيناريوهات مستقلة، ووصل متوسط الخطأ لحدث انكشاف القلب إلى حوالي 32 ثانية.

---

## Interview Talking Points

**What problem does this project solve?**
It gives reactor operators forward-looking information instead of just current sensor readings — how long a pump has left before failure during normal operation, what type of accident is unfolding, and how many seconds remain before the next escalation point during that accident.

**Why two separate models for Phase 1?**
The LSTM predicts a continuous RUL value, while the Random Forest classifier predicts a binary risk flag and the specific fault type. The Cox model adds a fleet-wide view, ranking which pumps are statistically closest to failure based on survival analysis rather than a single regression number.

**Why a separate classifier for accident type before the time-to-event model?**
The time-to-event model in Phase 2b is trained specifically on LOCA and LOCAC patterns. Before applying it, the system needs to know that a LOCA-type event is actually what's happening rather than, say, a steam generator tube rupture, which has a completely different escalation pattern. The classifier acts as the routing step that determines which downstream model and procedure applies.

**Why CNN plus Bidirectional LSTM for the classifier?**
The Conv1D layers extract short, local patterns in the sensor window — things like a sudden pressure spike — efficiently, before the sequence is handed to the LSTM layers, which model the longer-term temporal trend across the 500-second window. This combination trains faster and generalizes better than relying on LSTM alone for this length of sequence.

**What is the weakest part of the classifier results?**
MD (a control malfunction class) is frequently confused with SLBOC by the model — MD recall is only about 25%, with most of those windows being misclassified as SLBOC. Exploratory plots in the notebook show their pressure, temperature, and power signatures are nearly indistinguishable within a 500-second window, so this isn't a training bug — it's a genuine limitation of the chosen window length and feature set for telling those two accident types apart. LOCA and LOCAC show a similar but milder confusion, since LOCAC is just a LOCA with the emergency cooling system responding, so their early-phase signatures naturally overlap before the ECCS effect becomes visible.

**What is the weakest part of the time-to-event results?**
The H2 Significant and Clad Overheat milestones have far fewer scenarios reaching those severity levels in the dataset, so their error estimates are less reliable. This is flagged explicitly in the results rather than hidden, and is the clearest direction for future work — more severe ECCS-failure scenarios are needed.

**Why use quantile regression for Phase 2 instead of a single prediction?**
A single number hides uncertainty. Predicting the 10th, 50th, and 90th percentile gives operators a confidence band — if that band is wide, the system flags the prediction as uncertain rather than presenting false precision during a safety-critical event.

**Why use grouped cross-validation instead of a random split?**
Each accident scenario is a time series. Rows within one scenario are highly correlated, so a random row-level split would let the model see future rows from the same scenario during training, producing misleadingly good results. Splitting by whole scenario groups forces the model to generalize to accidents it has never seen.

**How would you complete the project toward the original concept?**
The main missing piece is connecting Phase 2 predictions to a document-grounded retrieval system based on actual IAEA and Rosatom emergency operating procedures, the same way Phase 1 already retrieves maintenance steps from its knowledge base. The current Phase 2 advisory output is rule-based rather than retrieval-based, and the MD/SLBOC classification confusion would need to be resolved before the classifier could be trusted as a routing step in a live system.
