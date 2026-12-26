<p align="center"><img src="https://raw.githubusercontent.com/Mouhamed-Rayen-Dhaouadi/Mouhamed-Rayen-Dhaouadi/main/assets/diabetes.svg" width="600" alt="Diabetes readmission" /></p>

# Diabetes readmission

Which diabetic patients are most likely to return to hospital within 30 days? This project cleans the *Diabetes 130-US Hospitals* data, trains a model and shows the result in a small web app, MediRisk.

> This is a student project. It must not be used for medical decisions.

## Results

The model is a random forest, tested on 34,688 hospital stays. No patient appears in both the training and the test data.

| Metric | Score |
|---|---|
| ROC AUC | 0.663 |
| PR AUC | 0.209 (random: 0.114) |
| Recall | 0.576 |
| F1 | 0.274 |

The model is modest at predicting one patient, but useful for sorting them into groups:

| Risk level | Share of patients | Really readmitted |
|---|---|---|
| High | 10% | **24.6%** |
| Medium | 20% | 16.2% |
| Low | 70% | 8.2% |
| *All patients* | *100%* | *11.4%* |

The high-risk group returns about twice as often as the average.

## Method

1. **Cleaning:** 101,766 raw stays become 99,340, with no missing value.
2. **Split by patient**, 65% for training and 35% for testing, so the model cannot recognise someone it has already seen.
3. **Imbalance:** balanced class weights worked better than SMOTE.
4. **Clustering:** K-Means describes five patient profiles, separately from the risk score.

**Known limit:** the risk levels were set on the test data, without a separate validation set. Their rates may be a little optimistic.

## Run the app

```bash
git clone https://github.com/Mouhamed-Rayen-Dhaouadi/diabetes-readmission-ml.git
cd diabetes-readmission-ml
pip install scikit-learn==1.9.1 streamlit pandas joblib
streamlit run app.py
```

## Files

| Path | Content |
|---|---|
| `notbooks/lab_diabetes.ipynb` | Data preparation, model comparison and clustering |
| `notbooks/02_modele_final.ipynb` | Final model and risk levels |
| `app.py` | The MediRisk app (in French) |
| `models/` | Trained model, clusters and settings |
| `presentation/` | Report (in French) |
