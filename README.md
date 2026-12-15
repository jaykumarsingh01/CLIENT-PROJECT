# DATA SCIENCE CLIENT-PROJECT  


# 🏦 Bank GoodCredit – Credit Risk Prediction & Customer Creditworthiness Analysis

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange)
![SQL](https://img.shields.io/badge/SQL-MySQL-blue?logo=mysql&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?logo=numpy&logoColor=white)
![Status](https://img.shields.io/badge/Project-In%20Progress-yellow)

---

## 📌 Project Overview

**Bank GoodCredit – Credit Risk Prediction and Customer Creditworthiness Analysis** is an end-to-end Data Science and Machine Learning project focused on evaluating the creditworthiness of existing credit card customers and identifying customers who may have a higher probability of credit default.

In the banking and financial services industry, assessing customer creditworthiness is an important part of managing financial risk. Banks need to understand customers' historical payment behaviour, outstanding balances, credit utilisation, previous enquiries, and other financial characteristics before making credit-related decisions.

The objective of this project is to develop a Machine Learning classification model that can distinguish between customers with good and bad credit histories.

By analysing historical customer account information, payment records, enquiry information, and demographic features, the project aims to identify meaningful patterns associated with credit risk.

The ultimate goal is to build a reliable predictive model that can support data-driven credit risk assessment and help financial institutions make better-informed decisions.

**Project Type:** Client-Based Data Science Project  
**Client:** Bank GoodCredit  
**Project Reference:** PRCL-0015  
**Domain:** Banking & Financial Services  
**Category:** Credit Risk Analytics / Machine Learning  
**Target Variable:** `Bad_label`

---

## 🎯 Business Problem Statement

Banks and financial institutions provide credit cards and other financial products to customers. However, not every customer has the same repayment behaviour or creditworthiness.

Some customers maintain a good repayment history, while others may experience delayed payments, outstanding balances, or financial difficulties.

Identifying potentially risky customers is important for reducing credit default risk.

Bank GoodCredit wants to predict the creditworthiness of its existing credit card customers using historical customer information.

The prediction will help identify customers who have good credit histories and customers who fall into the bad credit category.

### Business Objective

The primary objective is to develop a Machine Learning model that predicts whether a customer belongs to the good credit category or the bad credit category.

The target variable is:

| Target Value | Description |
|---|---|
| 0 | Customer has Good Credit History |
| 1 | Customer has Bad Credit History (30 DPD+ bucket) |

**DPD:** Days Past Due.

A customer falling into the 30 DPD+ category is considered to have a bad credit history according to the project specification.

The model will analyse historical customer information and identify patterns that contribute to credit risk.

---

## 🎯 Project Objectives

The major objectives of this project are:

1. Understand the banking business problem and credit risk assessment process.
2. Retrieve customer information from the MySQL database.
3. Perform data exploration and identify important patterns.
4. Analyse historical payment behaviour and customer account information.
5. Perform data cleaning and preprocessing.
6. Handle missing values and inconsistent data.
7. Perform feature engineering to create meaningful credit-related variables.
8. Identify important features contributing to credit risk.
9. Build and compare multiple Machine Learning classification algorithms.
10. Evaluate model performance using appropriate classification metrics.
11. Calculate and analyse the Gini coefficient.
12. Evaluate model performance through decile-based rank ordering.
13. Compare the developed model against the provided benchmark.
14. Generate meaningful business insights from the analysis.

---

## 🗂️ Dataset Description

The project uses customer-related information stored in a MySQL database.

According to the project documentation, the data is organised into three major tables.

### 1. Customer Account Data – `Cust_Account`

This table contains historical customer account information and payment history.

Some important fields include:

| Column | Description |
|---|---|
| dt_opened | Date the record was opened |
| customer_no | Customer identifier |
| upload_dt | Data upload date |
| acct_type | Account type |
| owner_indic | Account ownership indicator |
| opened_dt | Account opening date |
| last_paymt_dt | Last payment date |
| closed_dt | Account closing date |
| reporting_dt | Reporting date |
| high_credit_amt | Highest credit amount |
| cur_balance_amt | Current outstanding balance |
| amt_past_due | Amount past due |
| paymenthistory1 | Historical payment information |
| paymenthistory2 | Additional payment history |
| creditlimit | Credit limit |
| cashlimit | Cash credit limit |
| rateofinterest | Interest rate |
| paymentfrequency | Payment frequency |
| actualpaymentamount | Actual payment amount |

### 2. Customer Enquiry Data – `Cust_Enquiry`

This table contains historical customer enquiry information, including enquiry amount and enquiry purpose.

Important fields:

| Column | Description |
|---|---|
| dt_opened | Record opening date |
| customer_no | Customer identifier |
| upload_dt | Data upload date |
| enquiry_dt | Enquiry date |
| enq_purpose | Purpose of enquiry |
| enq_amt | Enquiry amount |

This information can help analyse customer credit-seeking behaviour and enquiry patterns.

### 3. Customer Demographics Data – `Cust_Demographics`

This table contains customer application and demographic information.

Important fields:

| Column | Description |
|---|---|
| dt_opened | Record opening date |
| customer_no | Customer identifier |
| entry_time | Entry timestamp |
| feature_1 to feature_79 | Anonymised customer features |
| Bad_label | Target variable |

**Note:** The demographic features are anonymised in accordance with the data privacy policies mentioned in the project documentation.

---

## 🔍 Exploratory Data Analysis (EDA)

Exploratory Data Analysis is an important stage of this project because it helps understand the underlying structure of customer data before building Machine Learning models.

The following analysis activities are planned:

### 1. Data Understanding

- Understand the number of records and columns.
- Examine data types.
- Identify unique customer identifiers.
- Understand relationships between the three tables.
- Analyse the target variable.

### 2. Data Quality Analysis

- Identify missing values.
- Detect duplicate records.
- Check inconsistent data types.
- Identify invalid dates.
- Examine outliers.
- Analyse unusual financial values.

### 3. Univariate Analysis

Analyse individual variables to understand their distributions.

Examples:

- Distribution of current balance.
- Distribution of credit limits.
- Distribution of past-due amounts.
- Payment amount distribution.
- Customer enquiry amount distribution.

### 4. Bivariate Analysis

Study relationships between different variables.

Examples:

- Credit utilisation versus bad credit history.
- Payment behaviour versus credit risk.
- Enquiry frequency versus creditworthiness.
- Outstanding balance versus bad credit history.

### 5. Target Variable Analysis

Analyse the distribution of:

`Bad_label`

- Good credit customers.
- Bad credit customers.
- Class imbalance.
- Percentage distribution of both classes.

This analysis will help determine suitable preprocessing and model evaluation strategies.

---

## ⚙️ Feature Engineering

Feature Engineering is one of the most important components of credit risk modelling.

The objective is to transform raw customer information into meaningful variables that can help Machine Learning algorithms identify credit risk patterns.

The project documentation also provides several suggested features and their corresponding gain values.

Some of the suggested features are:

| Feature | Description |
|---|---|
| payment_history_avg_dpd_0_29_bucket | Average count of accounts in the 0–29 DPD bucket throughout payment history |
| total_diff_lastpaymt_opened_dt | Total difference between last payment date and account opening date |
| min_months_last_30_plus | Minimum months before the first 30+ DPD occurrence |
| utilisation_trend | Credit utilisation trend |
| count_enquiry_recency_365 | Number of enquiries in the last 365 days |
| Ratio_currbalance_creditlimit | Ratio of current balance to total credit limit |
| mean_diff_lastpaymt_opened_dt | Average difference between last payment date and account opening date |
| mean_diff_open_enquiry_dt | Average difference between account opening date and enquiry date |
| payment_history_mean_length | Average length of payment history |
| max_freq_enquiry | Most frequent enquiry purpose |
| count_enquiry_recency_90 | Number of enquiries in the last 90 days |
| perc_unsecured_others | Ratio of secured loan enquiry purpose to total enquiry purposes |

### Feature Gain Information

The project documentation provides the following suggested feature gain values:

| Feature | Gain |
|---|---:|
| payment_history_avg_dpd_0_29_bucket | 0.04565 |
| total_diff_lastpaymt_opened_dt | 0.04083 |
| min_months_last_30_plus | 0.03822 |
| utilisation_trend | 0.03752 |
| count_enquiry_recency_365 | 0.03622 |
| Ratio_currbalance_creditlimit | 0.03564 |
| mean_diff_lastpaymt_opened_dt | 0.03218 |
| mean_diff_open_enquiry_dt | 0.03106 |
| payment_history_mean_length | 0.02926 |
| max_freq_enquiry | 0.02450 |
| count_enquiry_recency_90 | 0.02380 |
| perc_unsecured_others | 0.02343 |

These values are reference feature suggestions from the project documentation, not results independently generated by this implementation.

---

## 🤖 Machine Learning Approach

The project focuses on developing a binary classification model.

The model will predict whether a customer has good or bad credit history.

### Target Variable

`Bad_label`

- 0 – Good Credit History
- 1 – Bad Credit History

### Proposed Machine Learning Algorithms

The following algorithms can be evaluated during model development:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. Extra Trees Classifier
5. Gradient Boosting Classifier
6. XGBoost Classifier
7. LightGBM Classifier (if available and appropriate)

The final model will be selected based on validation performance, generalisation ability, interpretability, and business requirements.

### Model Development Workflow

1. Load and understand the dataset.
2. Perform data preprocessing.
3. Handle missing values.
4. Create meaningful features.
5. Perform feature selection.
6. Split data into training and validation datasets.
7. Train multiple classification models.
8. Tune model hyperparameters.
9. Evaluate classification performance.
10. Calculate Gini coefficient.
11. Perform decile-based rank ordering.
12. Select the final model.

---

## 📊 Model Evaluation Metrics

In credit risk modelling, selecting a model based only on accuracy may not be sufficient.

Therefore, multiple evaluation metrics will be considered.

### 1. Accuracy

Measures the proportion of correctly classified observations.

Formula:

Accuracy = (TP + TN) / (TP + TN + FP + FN)

### 2. Precision

Measures how many customers predicted as bad credit customers actually belong to the bad credit category.

Precision = TP / (TP + FP)

### 3. Recall

Measures how many actual bad credit customers are correctly identified.

Recall = TP / (TP + FN)

### 4. F1-Score

The harmonic mean of precision and recall.

F1 = 2 × (Precision × Recall) / (Precision + Recall)

### 5. ROC-AUC

Measures the model's ability to distinguish between good and bad credit customers across different classification thresholds.

### 6. Gini Coefficient

The Gini coefficient is an important evaluation measure in credit risk modelling.

Formula:

Gini = 2 × AUC - 1

The project documentation mentions a benchmark Gini value of **37.9**.

The developed model will be evaluated against this benchmark.

### 7. Rank Ordering / Decile Analysis

Rank ordering is used to examine whether the model successfully separates customers according to their predicted risk.

Customers can be divided into ten groups (deciles) based on predicted risk scores.

The percentage of bad customers in each decile will be analysed to understand how effectively the model ranks high-risk and low-risk customers.

---

## 🛠️ Technology Stack

The following technologies and libraries are planned for the project.

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| MySQL | Database connectivity and data retrieval |
| SQL | Querying and extracting customer data |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Scikit-learn | Machine Learning |
| XGBoost | Gradient boosting |
| Jupyter Notebook | Exploratory analysis and experimentation |
| Git & GitHub | Version control and project management |

---

## 📁 Project Structure

The repository is organised to maintain a structured and understandable Machine Learning workflow.

```text
Bank-GoodCredit-Credit-Risk-Prediction/
│
├── README.md
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_Data_Collection.ipynb
│   ├── 02_Data_Understanding.ipynb
│   ├── 03_EDA.ipynb
│   ├── 04_Data_Preprocessing.ipynb
│   ├── 05_Feature_Engineering.ipynb
│   ├── 06_Feature_Selection.ipynb
│   ├── 07_Model_Training.ipynb
│   └── 08_Model_Evaluation.ipynb
│
├── src/
│   ├── data_collection.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   └── evaluation.py
│
├── models/
│
├── reports/
│   ├── visualizations/
│   └── model_results/
│
├── requirements.txt
│
└── .gitignore
```

*Note: This is a suggested project structure. Files and folders will be updated as development progresses.*

---

## 🚀 Installation and Setup

Follow the steps below to set up the project locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY-NAME.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Bank-GoodCredit-Credit-Risk-Prediction
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

For Linux / macOS:

```bash
source venv/bin/activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the notebooks directory and execute the notebooks in the appropriate sequence.

---

## 📦 Python Libraries

The project uses or may use the following Python libraries:

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
```

Additional libraries may be included depending on the final modelling approach.

---

## 📈 Expected Business Benefits

The project aims to provide the following business benefits:

- Better identification of customers with potential credit risk.
- Improved understanding of customer repayment behaviour.
- Identification of important financial indicators associated with bad credit history.
- More consistent data-driven credit risk assessment.
- Better customer risk segmentation.
- Support for credit risk management decisions.
- Improved analytical understanding of customer account and enquiry patterns.

The model will serve as a decision-support tool and should not independently determine credit approval or rejection without appropriate business policies and human oversight.

---

## 🔮 Future Enhancements

The following improvements can be explored in future versions:

1. Develop an interactive credit risk prediction dashboard.
2. Build a web-based application for credit risk assessment.
3. Integrate the trained Machine Learning model through Flask or FastAPI.
4. Add customer-level risk scoring.
5. Implement SHAP for model explainability.
6. Develop model monitoring and performance tracking.
7. Create an interactive Power BI dashboard.
8. Implement automated data preprocessing pipelines.
9. Explore advanced ensemble learning techniques.
10. Add model drift monitoring and periodic retraining.

---

## 🔐 Data Privacy and Security

Customer financial information is sensitive.

Therefore, the following security practices should be followed:

- Do not upload confidential customer records to public repositories.
- Never expose database usernames or passwords.
- Use environment variables for database credentials.
- Exclude sensitive files through `.gitignore`.
- Do not publish personally identifiable information.
- Follow the applicable data access and usage policies.

The original client dataset and database credentials are not included in this public repository.

---

## 📚 Project Reference

**Client:** Bank GoodCredit  
**Project Reference:** PRCL-0015  
**Program:** Certified Data Scientist  
**Project Domain:** Banking – Risk Analytics  
**Project Category:** Data Science / Machine Learning

This project is based on the client business case and project documentation provided as part of the DataMites Project Mentoring Program.

---

## 👨‍💻 Author

**Jay Kumar Singh**

B.Tech – Computer Science and Engineering (Data Science)

### Areas of Interest

- Data Science
- Machine Learning
- Artificial Intelligence
- Python Programming
- SQL and Database Management
- Data Analytics
- Predictive Modelling

### Connect With Me

- GitHub: https://github.com/YOUR-USERNAME
- LinkedIn: https://www.linkedin.com/in/YOUR-LINKEDIN-USERNAME/

---

## ⭐ Acknowledgements

I would like to acknowledge DataMites for providing the client project opportunity and project mentoring documentation.

This project provides an opportunity to apply Data Science and Machine Learning concepts to a real-world banking and financial risk management problem.

---

## 📌 Project Status

**Currently:** Project setup and development.

The complete workflow, including data understanding, exploratory data analysis, feature engineering, Machine Learning model development, and model evaluation, will be documented as the project progresses.

---

⭐ If you find this project interesting, consider giving this repository a star!

**Learning by building. Improving through experimentation. Solving real-world business problems with Data Science and Machine Learning.**
