# EdgeSentinel

Explainable intrusion detection for IoT networks, from dataset to a running prototype.

EdgeSentinel scores IoT traffic as it arrives over MQTT, flags botnet activity, names the likely attack and explains each alert in plain English ("packet rate from this device over the last minute: 23,610, typical for this device: 99.5"). Analysts review alerts on a dashboard and mark false positives.

The project is also a case study in **not trusting headline accuracy**. Its own explainability tests found two flaws in the standard N-BaIoT benchmark. The models here are trained and reported with both of them corrected.

```mermaid
flowchart LR
    R[Replayer<br/>held-out N-BaIoT flows] -- MQTT<br/>edgesentinel/flows/# --> B[(Mosquitto)]
    B --> C[API consumer<br/>micro-batches]
    C --> D[Detector<br/>calibrated XGBoost · attack type · TreeSHAP<br/>optional per-device Isolation Forest]
    D --> S[(SQLite<br/>alerts · devices · feedback)]
    D -- edgesentinel/alerts/# --> B
    S --> A[FastAPI<br/>/score /alerts /devices /stats]
    A --> UI[Streamlit dashboard<br/>live alerts · investigate · feedback]
```

## Results at a glance

All numbers are on held-out data: the last 15% of every capture, after a time gap.

| Question | Answer | Source |
|---|---|---|
| Benign vs attack, devices seen in training | **0.9997 macro-F1**, false-positive rate 0.022%, 99.98% of attacks caught | [phase1](reports/phase1/results.md) |
| Same, on test rows never seen in training | 0.9998 macro-F1, FPR 0.00% | [novel rows](reports/phase1/novel_rows.md) |
| A device never seen in training (leave-one-device-out, 9 folds) | 99.98% of attacks caught, mean FPR 1.09% (0%–9.5% by device) | [phase2](reports/phase2/results.md) |
| Naming the attack type (11 classes) | 0.755 macro-F1 (temporal split), 0.69 on never-seen rows. Mirai types ≈ 1.0; Gafgyt TCP/UDP are indistinguishable in this data | [phase1](reports/phase1/results.md) |
| Unsupervised per-device profiles (no attack labels) | catch 58% of attacks vs 24% for one global profile | [phase2](reports/phase2/results.md) |
| Are explanations faithful? | Resetting an alert's top-5 SHAP features to normal values clears 90% of alerts; resetting 5 random features clears 2% | [phase3](reports/phase3/results.md) |
| Live pipeline, 15,000 flows at 500 flows/s over MQTT | 0 errors, end-to-end latency p50 36 ms / p95 90 ms, alert precision 99.98% | [phase4](reports/phase4/results.md) |

## Findings worth knowing

1. **The capture-timestamp leak.** In N-BaIoT, the "jitter" (gap between packets) mean and variance for a brand-new connection are computed from time zero, so they contain the absolute capture time (≈1.5×10⁹ s, Sept 2017). A model trained on all 115 features put 45% of its attribution on these 10 features. A stability test exposed the problem: changing one of them by 1% flipped 21.5% of alerts to "benign". The model was partly recognizing *when* each attack was recorded. Those 10 features are removed (`config.ARTIFACT_FEATURES`). This also showed the 11-class score had been inflated from 0.755 to 0.879.
2. **Duplicates and impossible labels.** 40% of rows are exact duplicates. The Gafgyt TCP and UDP floods collapse to about 50 distinct feature vectors, and one vector covers 137,737 rows labelled both TCP and UDP. No model can separate those two classes. A random train/test split hides this: it places 37% of test rows identically in the training set, and reports 0.879 where the honest temporal split gives 0.755.
3. **Per-device thresholds didn't help.** Thresholds set on a device's early benign traffic did not hold later, because benign behavior drifts. Combining the classifier with per-device anomaly detection added false positives without catching more attacks on known devices. The anomaly layer also costs about 9× latency, so it ships **off by default** (`EDGESENTINEL_ANOMALY=on` enables it for unlabeled new devices).
4. **New devices are the real risk.** One camera, unseen in training, had 9.5% of its normal traffic flagged. Generalizing across devices, not raw accuracy, is the open problem.

## How it works

| Phase | What | Entry point |
|---|---|---|
| 1 | Stream N-BaIoT (9 devices, 11 classes), keep an order-preserving sample, temporal split with embargo, leakage checks, LogReg / Random Forest / XGBoost | `edgesentinel.data.download`, `edgesentinel.train_baselines`, `edgesentinel.evaluate_novel` |
| 2 | Per-device Isolation Forest baselines, hybrid detection, leave-one-device-out | `edgesentinel.train_device_aware` |
| 3 | Exact TreeSHAP (XGBoost built-in), plain-English reasons, stability and deletion-faithfulness tests, isotonic calibration | `edgesentinel.explain_and_calibrate` |
| 4 | Detector bundle, MQTT consumer, FastAPI service, SQLite alert store, dataset replayer, benchmark | `edgesentinel.serving.api`, `edgesentinel.stream.replay`, `edgesentinel.benchmark` |
| 5 | Streamlit dashboard: live alerts, per-device view, alert investigation with SHAP reasons, analyst feedback | `dashboard/app.py` |
| 6 | Docker Compose (broker, API, dashboard, replayer), 25 unit/API tests | `docker-compose.yml`, `tests/` |

**Methodology**
- **Temporal split, not random.** Features are sliding-window statistics, so neighbouring rows are near-identical. Each capture trains on its first 70%, validates on the next 15% and tests on the last 15%, with a 2% gap dropped at each boundary.
- **Preprocessing is fitted on training data only.** Transforms live inside model pipelines, and labels use a fixed class list.
- **IDS metrics, not just accuracy:** macro-F1, per-class F1, false-positive and false-negative rates, per-device false-positive rate, confusion matrices, and scores on never-seen rows.
- **Explanations are tested, not just displayed:** stability under small input noise, and faithfulness (does removing the cited features clear the alert?).

## Run it

Requirements: Python 3.12+, `bsdtar` (preinstalled on macOS), Docker for the broker.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
# macOS only: XGBoost needs OpenMP. `brew install libomp`, or reuse scikit-learn's copy:
scripts/fix_macos_openmp.sh .venv

.venv/bin/python -m pytest                       # 25 tests
.venv/bin/python -m edgesentinel.data.download   # ~1.5 GB download, keeps ~220 MB
scripts/run_experiments.sh                       # phases 1-3, ~30 min on a laptop
```

Live demo (three terminals):

```bash
docker run -d --name edgesentinel-mosquitto -p 1883:1883 \
  -v "$PWD/deploy/mosquitto.conf:/mosquitto/config/mosquitto.conf:ro" eclipse-mosquitto:2
EDGESENTINEL_MQTT_HOST=localhost .venv/bin/uvicorn edgesentinel.serving.api:app --port 8000
.venv/bin/streamlit run dashboard/app.py                                   # http://localhost:8501
.venv/bin/python -m edgesentinel.stream.replay --rate 300 --limit 20000    # start traffic
```

Or run everything in containers once `models/` and `data/processed/` exist: `docker compose --profile demo up --build`.

API: `GET /health`, `POST /score`, `GET /alerts`, `GET /alerts/{id}`, `POST /alerts/{id}/feedback`, `GET /devices`, `GET /stats`. Interactive docs are at `/docs`.

## Layout

```
src/edgesentinel/
  config.py                  paths, devices, classes, ARTIFACT_FEATURES
  data/                      download + sampling, loader, temporal splits, leakage checks
  models/                    baselines (LogReg, RF, XGBoost), per-device Isolation Forest profiles
  explain/                   feature descriptions, TreeSHAP, stability/faithfulness, calibration error
  evaluation/                IDS metrics, report rendering
  serving/                   detector bundle, SQLite store, MQTT consumer, FastAPI app
  stream/replay.py           MQTT replayer of held-out traffic
  train_baselines.py         phase 1        evaluate_novel.py   phase 1 (duplicates)
  train_device_aware.py      phase 2        explain_and_calibrate.py   phase 3
  benchmark.py               phase 4
dashboard/app.py             phase 5
reports/                     generated results (Markdown + JSON) for every phase
```

## Limitations

- **Replayed features, not live packet capture.** N-BaIoT features come from a Kitsune-style incremental statistics extractor, so the pipeline replays held-out feature vectors over MQTT. Running on live traffic needs the same extractor in front of it (Kitsune's *AfterImage*). That is the next step, and it isn't claimed here.
- **Lab data.** Each capture holds one device under one attack, with benign and attack traffic recorded in separate sessions, so strong scores here don't guarantee the same on a real network.
- **Sampling.** Results use an evenly spaced sample (≤40k benign and ≤8k rows per attack per device, 847k rows in total), not all 7M rows.
- **Docker image untested here.** The Compose file was written but the image wasn't built, because the development machine had about 1 GB of free disk. The broker container and all Python components were run and tested directly.
- **Security of the demo broker.** It allows anonymous access on localhost only. Add authentication and TLS before using it on any shared network.

Dataset: Meidan et al., *N-BaIoT: Network-based Detection of IoT Botnet Attacks Using Deep Autoencoders*, IEEE Pervasive Computing, 2018 ([UCI 442](https://archive.ics.uci.edu/dataset/442/detection+of+iot+botnet+attacks+n+baiot)).
