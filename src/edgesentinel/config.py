"""Project-wide paths, dataset metadata and defaults."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PARTS_DIR = DATA_DIR / "processed" / "parts"
DATASET_PATH = DATA_DIR / "processed" / "nbaiot_sample.parquet"
MANIFEST_PATH = DATA_DIR / "processed" / "manifest.json"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"

SEED = 42

# N-BaIoT (Meidan et al., 2018), UCI ML Repository dataset 442.
NBAIOT_BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00442"


@dataclass(frozen=True)
class Device:
    name: str          # folder name on the UCI server
    device_type: str   # coarse type used for device-aware modelling (Phase 2)
    has_mirai: bool = True


DEVICES: tuple[Device, ...] = (
    Device("Danmini_Doorbell", "doorbell"),
    Device("Ecobee_Thermostat", "thermostat"),
    Device("Ennio_Doorbell", "doorbell", has_mirai=False),
    Device("Philips_B120N10_Baby_Monitor", "baby_monitor"),
    Device("Provision_PT_737E_Security_Camera", "security_camera"),
    Device("Provision_PT_838_Security_Camera", "security_camera"),
    Device("Samsung_SNH_1011_N_Webcam", "webcam", has_mirai=False),
    Device("SimpleHome_XCS7_1002_WHT_Security_Camera", "security_camera"),
    Device("SimpleHome_XCS7_1003_WHT_Security_Camera", "security_camera"),
)

BENIGN = "benign"
GAFGYT_ATTACKS = ("combo", "junk", "scan", "tcp", "udp")
MIRAI_ATTACKS = ("ack", "scan", "syn", "udp", "udpplain")

# Fixed, data-independent class order so label encoding never depends on a split.
CLASSES: tuple[str, ...] = (
    BENIGN,
    *(f"gafgyt_{a}" for a in GAFGYT_ATTACKS),
    *(f"mirai_{a}" for a in MIRAI_ATTACKS),
)

# Columns that describe a row but must never be used as model input.
META_COLUMNS = ("device", "device_type", "family", "attack", "is_attack", "row_idx", "file_rows")

# Features removed before modelling. In N-BaIoT the jitter (inter-arrival time) mean and
# variance of a brand-new host-to-host channel are computed from timestamp 0, so they
# contain the absolute capture time (~1.5e9 s, i.e. Sept 2017; variance up to ~6e17).
# That value decays slowly into the normal range, so no cutoff can clean it, and a
# model trained on it learns *when* each attack was recorded. Phase 3's stability test
# found this: a 1% change to HH_jit_L5_mean flipped 21% of alerts. See reports/phase3.
ARTIFACT_FEATURES: tuple[str, ...] = tuple(
    f"HH_jit_L{lam}_{stat}" for lam in ("5", "3", "1", "0.1", "0.01") for stat in ("mean", "variance")
)

# Default sampling caps (rows kept per source file). The full dataset is ~7M rows /
# ~7 GB of CSV; these caps keep it laptop-sized while covering each file's whole time span.
DEFAULT_BENIGN_CAP = 40_000
DEFAULT_ATTACK_CAP = 8_000
