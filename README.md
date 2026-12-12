# ◈ Customer Churn Prediction | ChurnIQ

An end-to-end Machine Learning project that predicts customer churn using the IBM Telco Customer Churn dataset. Built with Python, Scikit-learn and Streamlit, featuring an interactive futuristic SaaS-style dashboard.

## 🚀 Project Overview

Customer churn is a major challenge for subscription-based businesses. Losing customers directly affects recurring revenue and business growth.

This project uses Machine Learning to identify customers who are likely to leave a telecommunications service. It also provides an interactive dashboard to explore customer behavior, analyze churn patterns and assess individual customer churn risk.

## ✨ Features

- **Customer Analytics Dashboard** – View customer count, churn rate, monthly revenue and revenue at risk.
- **Customer Explorer** – Filter and analyze customer segments.
- **Churn Prediction** – Predict customer churn using a trained Random Forest model.
- **Prediction Probability** – View estimated churn probability.
- **Prediction History** – Automatically save and review previous predictions.
- **Downloadable Records** – Export prediction history and filtered customer records as CSV files.
- **Data Quality Analysis** – Inspect missing values, duplicates and column information.
- **Futuristic UI** – Dark-themed interface with custom CSS styling and interactive visualizations.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib / Seaborn | Exploratory data analysis |
| Scikit-learn | Machine Learning |
| Plotly | Interactive visualizations |
| Streamlit | Web application |
| Joblib | Model persistence |
| HTML / CSS | Dashboard styling |

## 📊 Dataset

**IBM Telco Customer Churn Dataset**

The dataset contains customer information, services, account details, contract types and churn status.

Important features include:
- Customer tenure
- Monthly charges
- Total charges
- Contract type
- Internet service
- Payment method
- Customer demographics

Target variable: `Churn`

- `0` – No churn
- `1` – Churn

## 🤖 Machine Learning Workflow

1. Data collection
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Categorical feature encoding
5. Train-test splitting
6. Model training
7. Hyperparameter tuning using RandomizedSearchCV
8. Model evaluation
9. Model serialization using Joblib
10. Streamlit deployment interface

### Model Selection

**Random Forest Classifier**

The model was selected after comparing its performance with Logistic Regression.

Hyperparameter tuning used:
- RandomizedSearchCV
- 5-fold Stratified Cross-Validation
- F1-score optimization
- Class balancing

## 📈 Model Performance

Random Forest test-set results:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 76.86% |
| Precision | 54.60% |
| Recall | 76.20% |
| F1-score | 63.62% |
| ROC-AUC | 84.32% |

Cross-validation F1-score: **64.19%**

These results indicate that the model identifies a substantial proportion of customers who churn, while leaving room for further improvement.

## 📁 Project Structure

```text
Customer-Churn-Prediction/
│
├── app.py
├── Telco_Customer_Churn_Dataset.csv
├── prediction_history.csv
│
├── models/
│   ├── best_churn_model.pkl
│   ├── feature_columns.pkl
│   └── category_options.pkl
│
├── notebooks/
│   └── Data_Analysis.ipynb
│
├── requirements.txt
└── README.md
```

*Note: `prediction_history.csv` is generated automatically after the first prediction. Adjust the notebook filename and folder structure to match your actual repository.*

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Customer-Churn-Prediction.git
```

### 2. Navigate to the project directory

```bash
cd Customer-Churn-Prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

## 📦 Requirements

Create a `requirements.txt` file containing:

```text
streamlit
pandas
numpy
scikit-learn
joblib
plotly
```

**Important:** The scikit-learn version used to load the saved model should match the version used to train it. Check your training environment before deployment.

## 📸 Application Preview

Add your actual application screenshots here after uploading them to your GitHub repository.

Suggested screenshots:
1. Overview Dashboard
2. Customer Explorer
3. Churn Prediction
4. Prediction History
5. Data Quality Dashboard

## 🔮 Future Improvements

- Deploy the application online.
- Add customer-level retention recommendations.
- Improve model performance through additional experiments.
- Add feature explainability using SHAP.
- Integrate a cloud database for persistent prediction history.
- Add user authentication and role-based access.

## 🎯 Project Objective

The objective is to demonstrate an end-to-end Machine Learning workflow, from data preprocessing and model development to interactive business analytics and application deployment.

## 👨‍💻 Author

**Your Name**

Aspiring Data Analyst | Machine Learning Enthusiast

GitHub: https://github.com/YOUR-USERNAME

---

*Built as a practical Machine Learning and Business Analytics portfolio project.*
