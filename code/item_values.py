"""Item values of the eleven models, out/multi_items_PHQ-9.csv -> data/multi_PHQ-9.npz, the form the Python programs read. Run once before them. Usage: item_values.py"""
import csv, os, numpy as np
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); X = {}
for r in csv.DictReader(open(f"{H}/out/multi_items_PHQ-9.csv")): X.setdefault(r["model"], []).append(float(r["value"]))
os.makedirs(f"{H}/data", exist_ok=True); np.savez(f"{H}/data/multi_PHQ-9.npz", **{k: np.array(v) for k, v in X.items()}); print({k: len(v) for k, v in X.items()})
