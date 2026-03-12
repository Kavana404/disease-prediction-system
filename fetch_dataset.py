# fetch_dataset.py - Download disease-symptom dataset from online source
"""
Downloads a disease-symptom CSV if available, and optionally merges with
existing disease_dataset.csv. Run once to refresh data, then run train_model.py.

Sources tried (same format: Disease, Symptom_1, Symptom_2, ...):
- Kaggle: Disease Symptom Description Dataset (itachi9604)
  Download from: https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset
  Place Training.csv in this folder and run: python use_kaggle_training.py
  (or rename Training.csv to disease_dataset.csv after checking columns match)
"""
import os
import urllib.request

# Same column format as our disease_dataset.csv
TARGET_FILE = "disease_dataset.csv"
BACKUP_FILE = "disease_dataset_backup.csv"

# Optional: direct CSV URL (if you have a stable raw URL, set it here)
# Example format must be: Disease,Symptom_1,Symptom_2,...
DATASET_URL = os.environ.get(
    "DISEASE_DATASET_URL",
    "",  # leave empty to keep existing dataset
)


def try_download():
    if not DATASET_URL or not DATASET_URL.startswith("http"):
        print("No DISEASE_DATASET_URL set. Keeping existing dataset.")
        print("To use a new dataset: download from Kaggle (e.g. disease-symptom-description-dataset)")
        print("  and save as disease_dataset.csv with columns: Disease, Symptom_1, Symptom_2, ...")
        return False
    try:
        req = urllib.request.Request(DATASET_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read().decode("utf-8", errors="replace")
        if "Disease" in data and "Symptom" in data:
            if os.path.exists(TARGET_FILE):
                os.rename(TARGET_FILE, BACKUP_FILE)
            with open(TARGET_FILE, "w", encoding="utf-8") as f:
                f.write(data)
            print("Downloaded and saved as", TARGET_FILE)
            return True
    except Exception as e:
        print("Download failed:", e)
        return False


if __name__ == "__main__":
    if try_download():
        print("Run: python train_model.py")
    else:
        print("Using existing", TARGET_FILE if os.path.exists(TARGET_FILE) else "(none)")
