# Disease prediction – dataset and training

## Current dataset
- **disease_dataset.csv** – One row per case: `Disease`, `Symptom_1`, `Symptom_2`, … `Symptom_17`. Used by `train_model.py`.
- **Symptom-severity.csv** – Optional weights per symptom. Symptoms not listed get weight 1.0.

## Using a different dataset from online
1. **Same format**  
   Use a CSV with columns: `Disease`, `Symptom_1`, `Symptom_2`, … (symptom columns can vary).  
   Replace `disease_dataset.csv` with your file (or set `DATASET_FILE` in `train_model.py` to your filename).

2. **Download from Kaggle**  
   - Open [Kaggle – Disease Symptom Description Dataset](https://www.kaggle.com/datasets/itachi9604/disease-symptom-description-dataset).  
   - Download and unzip.  
   - If the CSV has a different format (e.g. one column per symptom with 0/1), you’ll need to convert it to `Disease,Symptom_1,Symptom_2,...` (one row per case, symptom names in columns).  
   - Save the converted file as `disease_dataset.csv` in this folder.

3. **Optional: download via URL**  
   - Set env var: `DISEASE_DATASET_URL=https://...raw...csv`  
   - Run: `python fetch_dataset.py`  
   - Then: `python train_model.py`

## Retrain the model
```bash
python train_model.py
```
This overwrites `disease_model.pkl`, `label_encoder.pkl`, and `symptoms_list.pkl`. Restart the Flask app to use the new model.
