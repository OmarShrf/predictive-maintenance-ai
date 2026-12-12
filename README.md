
# AI-Powered Predictive Maintenance System

An end-to-end machine learning application that classifies industrial equipment failures based on operational conditions using a Random Forest classifier.

## Live Application

[Launch the Application](https://omarshrf-predictive-maintenance-ai.streamlit.app/)

## Project Overview

This project demonstrates the complete machine learning development lifecycle, from exploratory data analysis and preprocessing to model training, evaluation, application development, and cloud deployment.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- Git and GitHub

## Dataset

The project uses the AI4I 2020 Predictive Maintenance Dataset, containing 10,000 synthetic industrial equipment observations.

### Input Features

- Product type
- Air temperature (K)
- Process temperature (K)
- Rotational speed (RPM)
- Torque (Nm)
- Tool wear (minutes)

### Target Variable

- 0: No machine failure
- 1: Machine failure

## Methodology

1. Exploratory data analysis and data quality assessment.
2. Statistical analysis and data visualization.
3. Feature selection and data leakage prevention.
4. One-hot encoding of categorical variables.
5. Stratified 80/20 training and testing split.
6. Random Forest classification using 100 decision trees.
7. Class imbalance handling using balanced class weights.
8. Model evaluation and serialization.
9. Interactive web application development.
10. Cloud deployment using Streamlit Community Cloud.

## Model Performance

The model was evaluated on 2,000 held-out testing observations.

| Metric | Result |
|---|---:|
| Accuracy | 97.85% |
| Failure Precision | 69.84% |
| Failure Recall | 64.71% |
| Failure F1-Score | 67.18% |

### Confusion Matrix

| Actual / Predicted | No Failure | Failure |
|---|---:|---:|
| No Failure | 1913 | 19 |
| Failure | 24 | 44 |

The model successfully detected 44 out of 68 actual failure observations, outperforming a majority-class baseline while demonstrating the challenges associated with imbalanced classification.

## Application Screenshots

### Normal Operating Conditions

![Normal Prediction](screenshots/normal_prediction.png)

### Failure Prediction

![Failure Prediction](screenshots/failure_prediction.png)

## Running the Application Locally

Clone the repository:

```bash
git clone https://github.com/OmarShrf/predictive-maintenance-ai.git
cd predictive-maintenance-ai
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows CMD:

```cmd
.venv\Scripts\activate.bat
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch the application:

```bash
python -m streamlit run app.py
```

To reproduce the analysis and model training:

```bash
python explore.py
python train.py
```

## Limitations

- The model was trained on synthetic data.
- The dataset contains significant class imbalance.
- The model missed 24 of 68 actual failure observations in the test set.
- Estimated failure probabilities have not been calibrated.
- The system classifies failure under supplied operating conditions rather than predicting time until failure.
- The application is an educational prototype and is not intended for industrial safety decisions.

## Dataset Attribution

AI4I 2020 Predictive Maintenance Dataset (2020).

UCI Machine Learning Repository.

https://doi.org/10.24432/C5HS5C

Dataset license: Creative Commons Attribution 4.0 International (CC BY 4.0).

## Author

Omar Sharaf

Computer Science Student | King Abdulaziz University

[GitHub Profile](https://github.com/OmarShrf)
