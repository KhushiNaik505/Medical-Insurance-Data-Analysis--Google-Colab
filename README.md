# Medical Insurance Cost Prediction

Predicting individual medical insurance charges from age, BMI, smoking status and a few other personal attributes, using regression models in scikit-learn.

# Best model: tuned Gradient Boosting Regressor, test R² ≈ 0.90, RMSE ≈ 4,260, 5-fold CV R² ≈ 0.84.

# Problem

Insurers price policies from a customer's risk profile. This project asks two questions:

How accurately can yearly medical charges be predicted from basic attributes?
Which attributes drive the cost the most?
Dataset

Medical cost dataset with ~1.3k records and these columns:

# Column	Description
age	Age of the primary beneficiary
sex	Female / male
bmi	Body mass index
children	Number of dependents
smoker	Smoker yes / no
region	US residential region (4 values)
charges	Yearly medical charges (target)

Duplicate rows were removed before modelling.

# Approach
EDA: distributions, outliers, and a correlation heatmap. Charges are heavily right-skewed, and smokers form a clearly separate, higher-cost group.
Preprocessing (inside a scikit-learn Pipeline, so no data leakage):
RobustScaler on age, bmi, children
One-hot encoding on sex, smoker, region
Models compared: Linear Regression, Decision Tree, Random Forest, Gradient Boosting.
Evaluation: MAE, RMSE and R² on a held-out 20% test set, plus 5-fold cross-validated R² on the training set.
Tuning: RandomizedSearchCV (30 iterations, 5-fold) on Gradient Boosting over n_estimators, learning_rate, max_depth, subsample and min_samples_leaf.
Extras: log-transformed target experiment, predicted-vs-actual and residual plots, and permutation importance.
Results

# Default settings, before tuning:

Model	MAE	RMSE	Test R²	CV R² (mean)
Gradient Boosting	2,508	4,263	0.901	0.835
Random Forest	2,556	4,628	0.883	0.815
Linear Regression	4,182	5,958	0.807	0.724
Decision Tree	2,948	6,339	0.781	0.636

Tuned Gradient Boosting: learning_rate=0.01, n_estimators=500, max_depth=3, subsample=0.8, min_samples_leaf=10.

Model	RMSE	Test R²	CV R²
Tuned Gradient Boosting	fill in	fill in	fill in
Key findings
Smoking status is the dominant driver of cost. Permutation importance puts smoker at fill in% of total importance, followed by bmi and age.
Ensembles beat linear and single-tree models. The Decision Tree overfits (test R² 0.78 vs CV R² 0.64), while Gradient Boosting stays stable.
The same profile costs about 3× more for a smoker. For a 35-year-old male with BMI 28.5, 2 children, in the southwest, the model predicts about 6,983 for a non-smoker and 21,112 for a smoker.
Cross-validated R² (~0.84) is lower than test R² (0.90). Both are reported because a single split can be optimistic.
Limitations: the model tends to underpredict the very highest charges (see the residual plot), and the dataset is small and has no information on medical history.
Using the saved model

The saved file is a full pipeline, so it accepts raw values (no manual encoding):

python
import joblib
import pandas as pd

model = joblib.load("medical_insurance_gbr_pipeline.pkl")

sample = pd.DataFrame([{
    "age": 35, "sex": "male", "bmi": 28.5,
    "children": 2, "smoker": "yes", "region": "southwest",
}])
print(model.predict(sample)[0])   # ≈ 21,112

The model was saved with scikit-learn 1.6.1. Install that version to load it reliably.

# Repository contents
File	Purpose
Medical_Insurance.ipynb	Full analysis and modelling notebook
medical_insurance_gbr_pipeline.pkl	Trained Gradient Boosting pipeline
requirements.txt	Python dependencies
Run it yourself
bash
pip install -r requirements.txt
jupyter notebook Medical_Insurance.ipynb

requirements.txt:

pandas
numpy
matplotlib
seaborn
scikit-learn==1.6.1
joblib

The notebook reads the dataset from Google Drive in Colab. Update the file path to wherever you store insurance.csv.

# Tech stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn
