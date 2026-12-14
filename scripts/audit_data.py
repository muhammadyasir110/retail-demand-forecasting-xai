"""Phase 2/3: audit the raw Favorita files and write reports/data_audit.json.

Usage: python scripts/audit_data.py [--raw data/raw/favorita]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rdf.data import audit_raw, save_audit  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="data/raw/favorita")
ap.add_argument("--out", default="reports/data_audit.json")
a = ap.parse_args()
rep = audit_raw(a.raw)
save_audit(rep, a.out)
print(json.dumps(rep, indent=2))
