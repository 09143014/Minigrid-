import os
import re
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List

# avg_miim, avg_mite, avg_miimf, avg_mitef, avg_rdimte
def compute_from_excel_logs(storage_dir):
    excel_file = os.path.join(storage_dir, f"feature_metrics.xlsx")

    if os.path.exists(excel_file):
        df = pd.read_excel(excel_file)

        avg_miim = df['mi_image_image'].mean()
        avg_mite = df['mi_text_text'].mean()
        avg_miimf = df['mi_image_fusion'].mean()
        avg_mitef = df['mi_text_fusion'].mean()
        avg_rdimte = df['red_image_text'].mean()

    else:
        print(f"File not exists {excel_file}")
        return None, None, None, None, None

    return avg_miim, avg_mite, avg_miimf, avg_mitef, avg_rdimte

# rR: int
def extract_train(storage_dir, last=10):
    summary_file = os.path.join(storage_dir, f"train_logs.txt")
    with open(summary_file, "r") as f:
        logs = f.readlines()

    rR_means = []
    for line in logs:
        if "rR:μσmM" in line:
            # Extract the mean value (first value after rR:μσmM)
            match = re.search(r"rR:μσmM ([\d\-\.]+) [\d\-\.]+ [\d\-\.]+ [\d\-\.]+", line)
            if match:
                rR_means.append(float(match.group(1)))

    # Get last values and compute their mean
    if len(rR_means) >= last:
        last_v = rR_means[-last:]
        return np.mean(last_v)
    elif rR_means:
        return np.mean(rR_means)
    else:
        return None

# {'R'{'mean', 'std'. 'min', 'max'}. 'F'{'mean', 'std'. 'min', 'max'}}
def extract_eval(storage_dir):
    summary_file = os.path.join(storage_dir, f"eval_logs.txt")
    with open(summary_file, "r") as f:
        logs = f.readlines()

    for line in logs:
        if "F " in line and "FPS" in line and "D " in line and "R:μσmM" in line:
            # Extract F values
            f_match = re.search(r"F:μσmM ([\d\-\.]+) ([\d\-\.]+) ([\d\-\.]+) ([\d\-\.]+)", line)
            # Extract R values
            r_match = re.search(r"R:μσmM ([\d\-\.]+) ([\d\-\.]+) ([\d\-\.]+) ([\d\-\.]+)", line)

            if f_match and r_match:
                return {
                    "R": {
                        "mean": float(r_match.group(1)),
                        "std": float(r_match.group(2)),
                        "min": float(r_match.group(3)),
                        "max": float(r_match.group(4))
                    },
                    "F": {
                        "mean": float(f_match.group(1)),
                        "std": float(f_match.group(2)),
                        "min": float(f_match.group(3)),
                        "max": float(f_match.group(4))
                    }}
    return None

class ResultExtractor:
    """Extract and process experimental results"""

    def __init__(self, storage_dir: Path):
        self.storage_dir = Path(storage_dir)

    def extract_all_metrics(self, fi_mode: bool = False) -> Dict[str, Any]:
        try:
            train_grouped = extract_train(self.storage_dir)
            print(f"train_grouped:{train_grouped}")
            eval_grouped = extract_eval(self.storage_dir)
            print(f"eval_grouped:{eval_grouped}")
            if train_grouped is not None and eval_grouped is not None:
                if fi_mode:
                    feature_grouped = compute_from_excel_logs(self.storage_dir)
                    print(f"feature_grouped:{feature_grouped}")
                    metrics = {
                        "rR": train_grouped,
                        "R": eval_grouped['R']['mean'],
                        "F": eval_grouped['F']['mean'],
                        "avg_miim": feature_grouped[0],
                        "avg_mite": feature_grouped[1],
                        "avg_miimf": feature_grouped[2],
                        "avg_mitef": feature_grouped[3],
                        "avg_rdimte": feature_grouped[4],
                    }
                    print(f"this return: {eval_grouped['R']['mean']}")
                else:
                    metrics = {
                        "rR": train_grouped,
                        "R": eval_grouped['R']['mean'],
                        "F": eval_grouped['F']['mean'],
                    }
                    print(f"this return: {eval_grouped['R']['mean']}")
        except Exception as e:
            print(f"Error extracting training metrics: {e}")
        return metrics


def extract_results_from_directory(storage_dir: str, fi_mode: bool = False) -> Dict[str, Any]:
    """Main function to extract results from experiment directory"""

    print(f"Extracting results from: {storage_dir}")

    extractor = ResultExtractor(Path(storage_dir))
    metrics = extractor.extract_all_metrics(fi_mode)

    return metrics
