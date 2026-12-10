"""
Standardized CSV Trial and Telemetry Logger for all 4 PjBL tasks.
Logs every trial including failures, and exports time-series traces for Simulink comparison.
"""
import csv
import os
from datetime import datetime
from typing import Dict, Iterable, List


class CSVLogger:
    def __init__(self, filepath: str, fieldnames: List[str]):
        self.filepath = filepath
        self.fieldnames = list(fieldnames)
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        file_exists = os.path.isfile(filepath) and os.path.getsize(filepath) > 0
        if not file_exists:
            with open(self.filepath, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

    def log_row(self, row: Dict):
        clean_row = {k: row.get(k, "") for k in self.fieldnames}
        if "timestamp" in self.fieldnames and not clean_row["timestamp"]:
            clean_row["timestamp"] = datetime.now().isoformat(timespec="milliseconds")
        with open(self.filepath, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow(clean_row)

    def log_rows(self, rows: Iterable[Dict]):
        with open(self.filepath, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            for row in rows:
                clean_row = {k: row.get(k, "") for k in self.fieldnames}
                writer.writerow(clean_row)
