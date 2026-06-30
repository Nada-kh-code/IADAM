# Datasets

## Phase 1 — Pump Predictive Maintenance

**Industrial Pump Physics-Grounded Digital Twin**

A simulated industrial pump dataset with per-pump time series (`trajectory_id`) including:

- `vibration_g` — vibration amplitude
- `temperature_c` — operating temperature
- `power_factor` — electrical power factor
- `sensor_bias`, `sensor_drift`, `sensor_dropout`, `false_alarm_flag` — simulated sensor fault conditions
- `failure_type`, `maintenance_type` — categorical event labels
- `time_to_failure_hours` — regression target (RUL)
- `failure_event` — binary event indicator used for survival analysis

Source: Kaggle dataset `ishanpradhan95/industrial-pump-physics-grounded-digital-twin`

## Phase 1 — Maintenance Knowledge Base

A small JSON knowledge base describing common pump fault modes (bearing wear, overheating, cavitation, impeller damage) and their corrective maintenance steps. Used as the retrieval source for the Phase 1 advisory system.

Source: Kaggle dataset `hanaaelkhateeb/pump-protocol`

## Phase 2 — Nuclear Power Plant Accident Dataset

A set of simulated nuclear accident scenarios, organized into 18 category folders covering a wide range of accident types: LOCA, LOCAC (LOCA with ECCS response), SLBIC, SLBOC, MD, FLB, LLB, LR, RI, RW, SGATR, SGBTR, ATWS, LOF, LACP, Normal, SP, and TT.

The Phase 2b time-to-event model (`loca_accident_prediction.ipynb`) uses only the LOCA, LOCAC, and Normal subsets.

The Phase 2a accident classifier (`accident_classification/accident_type_classifier.ipynb`) uses 12 of the 18 categories — the six categories with only a single simulated scenario (ATWS, LOF, LACP, Normal, SP, TT) were excluded as insufficient for training or validation.

Each scenario is a CSV file with 10-second timestep readings, including:

- `LVCR` — core water level
- `P` — system pressure
- `TAVG`, `TSAT` — average and saturation temperature
- `TPCT` — peak cladding temperature
- `MH2` — hydrogen mass produced
- `WHPI`, `WLPI`, `FRCL` — ECCS flow rates (high-pressure injection, low-pressure injection, hydroaccumulator)
- `VOID`, `LSGA`, `LSGB`, `PWR`, `QRHR`, `PRB`, `RC131`, `WCFT`, `LVPZ` — additional plant state variables
- Around 96 sensor channels in total per scenario

Source: Kaggle dataset `nadakhaled98/nuclearpowerplantaccidentdataset`

---

Datasets are not included in this repository due to size and licensing. Download them from Kaggle and update the file paths at the top of each notebook before running locally.
