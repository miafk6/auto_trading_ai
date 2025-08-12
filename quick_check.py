import os, glob, joblib, json
from pathlib import Path

def latest(pattern):
    files = glob.glob(pattern)
    return max(files, key=os.path.getmtime) if files else None

# show what we actually have
print("Found in models/:")
for f in sorted(glob.glob("models/*")):
    print(" -", f)

models_pkl   = latest("models/models_basic_run_*.pkl")
scalers_pkl  = latest("models/scalers_basic_run_*.pkl")
selectors_pkl= latest("models/selectors_basic_run_*.pkl")
features_pkl = latest("models/features_basic_run_*.pkl")

print("\nLoading artifacts...")
models    = joblib.load(models_pkl)    if models_pkl   else {}
scalers   = joblib.load(scalers_pkl)   if scalers_pkl  else {}
selectors = joblib.load(selectors_pkl) if selectors_pkl else {}
features  = joblib.load(features_pkl)  if features_pkl else []

# metadata can be pkl OR json OR a folder — handle gracefully
metadata = None
meta_any = latest("models/metadata_basic_run_*")
if meta_any:
    if meta_any.endswith(".pkl"):
        metadata = joblib.load(meta_any)
    elif meta_any.endswith(".json"):
        with open(meta_any, "r") as f:
            metadata = json.load(f)
    else:
        print(f"Skipping metadata (not a pickle/json): {meta_any}")

print("\n✔ timeframes with models:", list(models.keys()))
print("✔ #features:", len(features))
for tf, m in models.items():
    print(f"  {tf}: {list(m.keys())}")
