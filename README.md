# Telco Customer Churn Prediction

CM2604 – Machine Learning | Individual Coursework | 2026/2027

## Project Overview

This project predicts whether a telecommunications customer will churn using supervised machine learning. Three classification algorithms are compared under baseline and tuned experimental settings.

## Dataset

The project uses the [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), containing 7,043 customer records and 21 columns. The target variable is `Churn` (0 = No, 1 = Yes).

## Methodology

- Exploratory data analysis and visualisation
- Missing value handling and customer ID removal
- Feature engineering: NumServices, AvgMonthlySpend and ChargeDelta
- Standardisation and one-hot encoding using preprocessing pipelines
- Stratified 80:20 training/test split with random seed 42
- Five-fold stratified cross-validation and GridSearchCV
- Baseline and tuned model comparison
- Threshold sensitivity, model interpretability and subgroup fairness analysis

## Models

- K-Nearest Neighbours (KNN)
- Logistic Regression
- Random Forest

Balanced class weights are applied to Logistic Regression and Random Forest in the tuned setting.

## Technologies

Python, Google Colab, Pandas, NumPy, Matplotlib, Seaborn and Scikit-learn.

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/MaheliN1218/TelcoChurn.git
   ```
2. Download the dataset from the Kaggle link above and save it as `Telco.csv` in the `Telco` folder of your Google Drive.
3. Open the EDA and modelling notebooks in Google Colab.
4. Mount Google Drive when prompted. The notebooks use the following dataset path:
   ```python
   DATA_PATH = "/content/drive/MyDrive/Telco/Telco.csv"
   ```
   Update this path if your dataset is stored elsewhere.
5. Run all cells in the EDA notebook, followed by the modelling notebook.

For local execution, install the required libraries using `pip install pandas numpy matplotlib seaborn scikit-learn jupyter`, remove the Google Drive mounting commands and update the dataset path.

## Evaluation

Models are compared using accuracy, precision, recall, F1-score, ROC-AUC and Average Precision. F1-score is the primary selection metric due to class imbalance.

The coursework report records the following test results:

| Model | Baseline F1 | Tuned F1 |
| --- | ---: | ---: |
| KNN | 0.5440 | 0.5944 |
| Logistic Regression | 0.6081 | 0.6143 |
| Random Forest | 0.5601 | 0.6364 |

Tuned Random Forest is the preferred model based on the reported mean cross-validation F1-score of 0.6324. It achieved a reported test recall of 78.61%. Rerun the notebooks to reproduce and verify these results.

## AI Ethics and Limitations

The project considers data minimisation, fairness across demographic groups, responsible customer profiling and human oversight. Post-deployment monitoring and periodic model evaluation are recommended. The dataset represents a single telecommunications context, limiting generalisability.

## Acknowledgements

- IBM Telco Customer Churn dataset, available through Kaggle.
- Scikit-learn documentation and libraries.
- OpenAI ChatGPT was used to assist with code development, simplification, interpretation and documentation.

This project was developed for academic purposes.
