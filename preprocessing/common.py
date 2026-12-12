import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
CLASSES = ["background", "kidney", "tumor", "cyst"]


def path(key):
    return ROOT / CFG["paths"][key]


def clinical():
    return {c["case_id"]: c for c in json.loads(path("clinical").read_text())}
