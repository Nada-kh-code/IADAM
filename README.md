# AI-Based Two-Phase Safety System for Nuclear Reactors

A machine learning system that supports reactor operators in two distinct safety contexts: predicting equipment failure before it happens during normal operation, and forecasting the timeline of escalating events during a Loss-of-Coolant Accident (LOCA). Phase 1 pairs its predictions with a retrieval-based knowledge layer that turns a fault classification into an actionable maintenance plan; Phase 2 pairs its predictions with an accident-type classifier and a rule-based advisory layer, with the retrieval-based version planned as future work.

This was developed as a graduation project in nuclear engineering / AI applications.

---

## Project Idea

Reactor safety relies on two very different time horizons. During normal operation, components such as pumps degrade gradually, and an unplanned shutdown caused by a failed pump is costly and avoidable if caught early. During an accident, the relevant time horizon shrinks from weeks to minutes, and operators need to know how much time remains before the next safety milestone is reached so they can act within the correct emergency procedure.

This project addresses both situations with a single two-phase architecture:

**Phase 1 — Predictive Maintenance.** Live sensor readings from a reactor pump are fed into a trained model that estimates Remaining Useful Life (RUL) and the probability of failure. When risk crosses a threshold, a retrieval-augmented system pulls the relevant maintenance procedure and returns it as an actionable plan, instead of just a number.

**Phase 2 — Accident Mitigation.** During a LOCA, indicators such as core water level, pressure, cladding temperature, and ECCS (Emergency Core Cooling System) flow rates are fed into a model trained to predict the time remaining until each of several escalating safety milestones — core uncovery, hydrogen production thresholds, and cladding overheat. This gives operators a forward-looking countdown rather than just a current reading.

The work completed so far implements both phases end-to-end: Phase 1 on a single pump asset, and Phase 2 across two complementary models on the full accident simulation dataset — an accident-type classifier that identifies which event is occurring, and a time-to-event predictor that forecasts how long until the next safety milestone within that accident.

---

## System Architecture

```
                    PHASE 1 — PREDICTIVE MAINTENANCE
                    (normal operation, slow time horizon)

  Pump sensors            Predictive models           Knowledge layer
  (vibration,        ->   LSTM (RUL regression)   ->   Retrieval-based
   temperature,           Random Forest             instructions from
   power factor)          (failure probability,      maintenance manual
                            fault type)
                           Cox Proportional Hazards
                           (survival analysis)


                    PHASE 2 — ACCIDENT MITIGATION
                    (LOCA event, fast time horizon)

  Accident indicators      Accident-type classifier    Time-to-event model
  (LVCR, pressure,    ->   CNN + Bidirectional LSTM ->  LightGBM quantile
   TPCT, MH2, ECCS         (which accident is            regressors (TTE per
   flow rates: WHPI,       occurring: LOCA, LOCAC,       milestone, q10/q50/q90)
   WLPI, FRCL)              SLBOC, MD, FLB, etc.)        LightGBM classifiers
                                                          (event occurrence
                                                          probability)
                                    |                            |
                                    v                            v
                                       Operator guidance
                              Milestone status, ECCS state,
                              time-to-next-event, rule-based
                              advisory line per scenario
```

Both phases follow the same pattern: a trained model converts raw sensor streams into a quantitative prediction, and a second layer translates that prediction into something an operator can act on. In Phase 2, the classifier and the time-to-event model are complementary — the classifier answers "what kind of accident is this," and the time-to-event model answers "how long until it gets worse," both running on the same underlying sensor stream.

---

## Phase 1 — Predictive Maintenance

### Dataset

Industrial pump dataset (physics-grounded digital twin simulation), containing time-series readings per pump (`trajectory_id`) with vibration, temperature, power factor, sensor fault flags, and labeled failure events with time-to-failure in hours.

### Pipeline

The notebook in `phase1_predictive_maintenance/` covers the full pipeline:

- Missing value handling with per-trajectory linear interpolation and forward/backward fill
- Removal of label-leakage columns (cost and recommendation fields that would not be available at prediction time)
- Feature engineering: lag features (1, 3, 5 steps), rolling mean/std (10-step window), and delta features for vibration, temperature, and power factor
- Group-aware train/test split (`GroupShuffleSplit` on `trajectory_id`) so no pump appears in both sets

### Models

| Model | Purpose | Output |
|---|---|---|
| LSTM (Keras) | Remaining Useful Life regression | Predicted hours until failure |
| Random Forest Classifier | Binary failure risk (within 24h) | Failure probability |
| Random Forest Classifier | Fault type classification | Bearing wear, overheating, cavitation, impeller damage |
| Cox Proportional Hazards (lifelines) | Survival analysis across the fleet | Survival probability, hazard ranking across pumps |

The LSTM is trained on scaled lag/rolling/delta features with early stopping and learning-rate reduction on plateau. The Random Forest models work directly on the diagnostic sensor readings. The Cox model is fit on one aggregated record per pump to rank assets by failure risk across the fleet and produce per-pump survival curves.

### Knowledge layer

When a pump is flagged as high risk, the fault type predicted by the classifier is used to query a small maintenance knowledge base (fault descriptions and corrective steps). A language model call retrieves and formats the relevant procedure into a step-by-step maintenance plan for that specific fault, rather than presenting the operator with a raw classification label.

### Live monitoring demonstration

The notebook includes a simulated live-monitoring loop that cycles through pump diagnostic reports, combining the RUL prediction, failure probability, predicted fault type, and the corresponding maintenance plan into a single console report per cycle.

---

## Phase 2a — Accident Type Classification

Before the time-to-event model can be useful, the system first needs to recognize which kind of accident is actually occurring. This component is a supervised classifier trained on the same simulation dataset, covering 12 distinct accident types rather than LOCA alone.

### Dataset

The full accident simulation set spans 18 scenario folders. Six categories were excluded from training because they contained only a single simulated run each (ATWS, LOF, LACP, Normal, SP, TT) — not enough data to train or validate a class reliably. The remaining 12 classes, each with 99 to 110 simulated scenarios, were used:

FLB, LLB, LOCA, LOCAC, LR, MD, RI, RW, SGATR, SGBTR, SLBIC, SLBOC

### Preprocessing

Each scenario is a multivariate time series with 96 sensor channels. Fixed-length sliding windows of 50 timesteps (500 seconds of simulated time) are extracted from each scenario, capped at 6,000 windows per file to keep the classes balanced relative to each other. This produced 429,727 labeled windows in total, split 80/20 with stratification, and scaled with a single StandardScaler fit on the training set.

Class weights were computed automatically (`sklearn.utils.class_weight`) and passed into training, since some accident types are naturally underrepresented relative to others after windowing.

### Model

A hybrid CNN plus Bidirectional LSTM architecture, built in Keras:

- Two Conv1D blocks (64 filters, batch-normalized) extract local temporal patterns before the sequence is downsampled
- Three stacked Bidirectional LSTM layers (128, 64, 32 units) capture longer-range temporal dependencies
- Global average pooling replaces a direct flatten, followed by a dense classification head with dropout for regularization
- Roughly 488,000 trainable parameters

Training used the Adam optimizer with early stopping and learning-rate reduction on plateau, both monitoring validation loss.

### Results

| Metric | Value |
|---|---|
| Test accuracy | 84.9% |
| Macro F1-score | 0.869 |

Per-class performance is uneven by design — six of the twelve classes (FLB, LLB, LR, SGATR, SGBTR, SLBIC) reach perfect or near-perfect precision and recall, because their sensor signatures are physically distinct. The remaining classes show the model's real limitation: LOCA and LOCAC are confused with each other in a meaningful fraction of windows (precision around 0.67–0.76), and MD is frequently misclassified as SLBOC (MD recall is only 0.25, while SLBOC recall is inflated to 0.93 partly by absorbing those misclassified MD windows).

This confusion is not a training artifact — initial exploratory plots in the notebook show that SLBOC and MD produce visually near-identical pressure, temperature, and power signatures, particularly in this 500-second window. Distinguishing them likely requires either a longer observation window, additional derived features that capture the specific physical mechanism separating the two accident types, or a longer training run, none of which were completed in this version. This is documented honestly in the results rather than masked by the strong overall accuracy figure.

---

## Phase 2b — LOCA Time-to-Event Prediction

### Dataset

Nuclear power plant accident simulation dataset, containing per-scenario time series (10-second timestep) across three categories: LOCA (uncontrolled), LOCAC (with ECCS response), and Normal operation. Each scenario tracks core water level, system pressure, cladding temperature, hydrogen mass, and ECCS flow signals over the course of the transient.

### The seven safety milestones

The model predicts time-to-event for seven escalating thresholds, defined directly on physical sensor readings:

| Milestone | Trigger condition | What it means |
|---|---|---|
| Safety Margin | LVCR < 6.0 m | Water level 2 m above the danger zone |
| Core Uncovery | LVCR < 4.0 m | Fuel rods begin to be exposed |
| H2 Onset | MH2 > 0.1 kg | First hydrogen from the zirconium-water reaction |
| H2 Noticeable | MH2 > 1.0 kg | Hydrogen accumulation becomes measurable |
| H2 Significant | MH2 > 5.0 kg | Hydrogen reaches a potentially hazardous level |
| Clad Overheat | TPCT > 1200 K | Cladding temperature crosses the damage threshold |
| Fuel Damage | TPCT > 1500 K | Onset of fuel melting |

### Time-to-event definition

Rather than measuring elapsed time from the start of the simulation, each milestone's target is defined as the countdown from the moment the previous milestone occurred. For example, if the safety margin is lost at t = 360s and core uncovery follows at t = 680s, the model learns to predict a 320-second window at t = 360s, counting down to zero as the core uncovery event approaches. This sequential definition produced a substantially tighter prediction window than counting from the start of the simulation — the core uncovery mean absolute error dropped from roughly 105 seconds (measured from t = 0) to about 32 seconds (measured from the previous milestone).

### Feature engineering

Beyond raw sensor values, the model uses physics-informed derived features: water level deficit and rate of change, pressure drop and gradient, subcooling margin, cladding heating rate, hydrogen production rate, and binary ECCS activation flags for high-pressure injection, low-pressure injection, and the hydroaccumulator system.

### Models

LightGBM gradient boosting is used for both prediction tasks:

- **Quantile regressors** (10th, 50th, 90th percentile) trained per milestone, giving a time-to-event estimate with an uncertainty band rather than a single point prediction
- **Binary classifiers** per milestone, predicting whether that milestone will be reached at all during the scenario

Models are evaluated with grouped, stratified cross-validation across scenarios (not random row splits), since rows within one simulated accident are highly correlated and the model must be tested on scenarios it has never seen.

### Results

| Milestone | Threshold | Mean absolute error | Validation method |
|---|---|---|---|
| Safety Margin | LVCR < 6.0 m | ~108 s | 5-fold cross-scenario |
| Core Uncovery | LVCR < 4.0 m | ~32 s | 5-fold cross-scenario |
| H2 Onset | MH2 > 0.1 kg | ~99 s | 4-fold cross-scenario |
| H2 Noticeable | MH2 > 1.0 kg | ~46 s | 4-fold cross-scenario |
| H2 Significant | MH2 > 5.0 kg | ~1025 s | 3-fold (limited scenario count) |
| Clad Overheat | TPCT > 1200 K | ~14 s | In-sample only (single scenario) |

Failure-occurrence classification reached perfect separation (AUC = 1.0) across all evaluated scenarios. The weaker results for H2 Significant and Clad Overheat reflect the limited number of severe scenarios in the dataset that actually reach those thresholds, rather than a modeling failure — this is a known limitation discussed below.

### Live monitoring dashboard

The notebook includes a console-based dashboard that, for a chosen scenario and point in time, displays ECCS system status (which injection systems are active), the predicted time remaining to each of the seven milestones with its uncertainty band, and a short rule-based advisory line (for example, flagging a rapid depressurization rate or recommending containment ventilation checks when hydrogen risk is high).

---

## What Has Been Implemented vs. The Full Concept

The original concept described a complete two-phase AI safety advisor: live sensor monitoring feeding predictive models, with predictions and current state passed to a retrieval-augmented system that returns instructions drawn from IAEA and Rosatom emergency operating procedures.

What has actually been built and validated in this repository:

- A full predictive maintenance pipeline (Phase 1) on a single pump asset, including RUL regression, failure classification, fault-type classification, survival analysis, and a working retrieval-based maintenance advisory loop
- An accident-type classifier (Phase 2a) covering 12 distinct accident categories, reaching 84.9% test accuracy and a macro F1-score of 0.869, with the specific weaknesses (LOCA/LOCAC and MD/SLBOC confusion) identified and explained rather than hidden
- A full LOCA time-to-event prediction pipeline (Phase 2b), including time-to-event regression with uncertainty bands and failure classification for seven safety milestones, validated with cross-scenario evaluation
- A rule-based advisory layer for Phase 2 (current implementation generates operator guidance from threshold logic on the predictions rather than a full document-grounded retrieval system)

What remains as future work toward the full concept described above:

- Connecting Phase 2 predictions to a retrieval system grounded in actual IAEA / Rosatom emergency operating procedure documents, in the same pattern already demonstrated for Phase 1's maintenance manual
- Resolving the MD/SLBOC and LOCA/LOCAC classification confusion in Phase 2a, most likely through additional physics-derived features or a longer observation window
- Replacing simulated/offline sensor feeds with a live data connection
- Expanding the LOCA dataset with more severe ECCS-failure scenarios to make the H2 Significant and Clad Overheat predictions reliable at the same standard as the earlier milestones
- Integrating the classifier, the time-to-event model, and both phases into a single operator-facing interface

---

## Tools and Technologies

- **Language:** Python
- **Data handling:** pandas, NumPy
- **Machine learning:** scikit-learn, XGBoost, LightGBM
- **Deep learning:** TensorFlow / Keras (LSTM, Bidirectional LSTM, Conv1D)
- **Survival analysis:** lifelines (Cox Proportional Hazards)
- **Visualization:** Matplotlib, Seaborn
- **Knowledge retrieval:** Google Generative AI API, JSON-based fault knowledge base
- **Environment:** Jupyter Notebook (developed on Kaggle, GPU-accelerated for the classifier)

---

## Repository Structure

```
reactor-safety-ai/
|
+-- phase1_predictive_maintenance/
|   +-- pump_predictive_maintenance.ipynb
|
+-- phase2_accident_mitigation/
|   +-- loca_accident_prediction.ipynb
|   +-- accident_classification/
|       +-- accident_type_classifier.ipynb
|
+-- docs/
|   +-- datasets.md
|
+-- README.md
+-- LICENSE
```

---

## Datasets

Both datasets are third-party and are not redistributed in this repository. See `docs/datasets.md` for sources and access details.

---

## Running the Notebooks

All three notebooks were developed on Kaggle and reference Kaggle dataset paths (and, for Phase 1, Kaggle secrets for the language model API key). The classifier notebook additionally expects GPU access for reasonable training time. To run them outside Kaggle:

1. Download the datasets listed in `docs/datasets.md`
2. Update the file paths near the top of each notebook to point to your local copy
3. Install the required packages: `pandas numpy scikit-learn xgboost lightgbm tensorflow lifelines matplotlib seaborn google-generativeai`
4. Set your own API key for the generative model used in the Phase 1 knowledge-retrieval step
5. Run cells in order

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

## Author

**[Your Full Name]**
GitHub: [github.com/YOUR_USERNAME](https://github.com/YOUR_USERNAME)
LinkedIn: [linkedin.com/in/your-profile](https://linkedin.com/in/your-profile)
