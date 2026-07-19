# 🎓 InsightEd

**An AI-Powered Student Dropout Prediction & Intervention Dashboard**

![InsightEd Banner](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![SQLite](https://img.shields.io/badge/sqlite-%2307405e.svg?style=for-the-badge&logo=sqlite&logoColor=white)

> **Live Demo:** https://insightedweb.streamlit.app/

**InsightEd** is a full-stack, machine learning web application designed for university counselors and administrators. It uses predictive modeling to identify students at risk of dropping out and, crucially, uses **SHAP explainability** to generate personalized, targeted intervention strategies for each student.

---

## ✨ Key Features

* **End-to-End ML Pipeline**: Trains a Random Forest classifier on 4,400+ student records (UCI dataset) using SMOTE for class imbalance, achieving high precision/recall on the minority dropout class.
* **Explainable AI (SHAP)**: Moves beyond "black box" predictions. Uses SHAP TreeExplainers to generate global beeswarm plots (cohort trends) and local waterfall plots (per-student risk drivers).
* **Personalized Action Plans**: The dashboard maps individual SHAP feature contributions to 15+ specific counselor actions (e.g., if "Tuition fees up to date" is a negative driver, it flags a financial aid intervention).
* **Role-Based Access Control (RBAC)**: Bcrypt-hashed authentication system. Counselors can upload and view batches; Administrators have access to cross-batch historical analytics.
* **Database Persistence**: Uses SQLite to track prediction histories over time, enabling longitudinal trend analysis and counselor workload tracking.
* **PDF & CSV Export**: One-click generation of beautifully formatted PDF risk reports for offline administrative use.

---

## 🏗️ Tech Stack

* **Frontend / UI**: [Streamlit](https://streamlit.io/) (with custom CSS / Glassmorphism UI)
* **Machine Learning**: `scikit-learn`, `imbalanced-learn` (SMOTE)
* **Model Explainability**: `shap`
* **Data Visualization**: `altair`, `matplotlib`
* **Database**: `sqlite3`
* **Authentication**: `streamlit-authenticator`
* **Reporting**: `fpdf2`

---

## 🚀 Quick Start (Local Development)

### 1. Clone the repository
```bash
git clone https://github.com/thelazyone5526/insighted_streamlit.git
cd insighted_streamlit
```

### 2. Install dependencies
It is recommended to use a virtual environment.
```bash
pip install -r requirements.txt
```

### 3. Run the application
```bash
streamlit run app.py
```

### 4. Demo Credentials
Log in to the local web app using the default test accounts:
* **Admin:** Username: `admin` | Password: `admin`
* **Counselor:** Username: `counselor` | Password: `counselor`

*(Note: In a production environment, use `utils/generate_auth_config.py` to generate secure bcrypt hashes).*

---

## 📂 Project Architecture

```text
insighted_streamlit/
├── app.py                     # App entry point & global CSS
├── pages/                     # Streamlit multi-page routing
│   ├── 1_Upload_&_Predict.py  # Inference, SHAP computation & batch saving
│   ├── 2_Dashboard.py         # Per-student SHAP waterfalls & Action Plans
│   ├── 3_Model_Evaluation.py  # Confusion matrix & RF vs LR benchmarks
│   ├── 4_Admin_View.py        # SQLite historical trend analytics
│   └── 5_About.py             # Project documentation
├── utils/                     # Core business logic
│   ├── auth.py                # RBAC & session management
│   ├── db.py                  # SQLite CRUD operations
│   ├── explain.py             # SHAP visualization handlers
│   ├── export.py              # PDF/CSV report generation
│   ├── predict.py             # Batch inference logic
│   └── preprocess.py          # Feature scaling & CSV validation
├── model/                     # Trained .pkl artifacts & feature schemas
├── data/                      # Synthetic sample CSVs for testing
└── students.db                # Auto-generated SQLite database
```

---

## 🧪 Testing the App

Don't have student data to test with? 
1. Navigate to the **Upload & Predict** page.
2. Click the **"Download Synthetic Test Data (50 students)"** button.
3. Upload that exact CSV back into the app to see the complete prediction, SHAP, and intervention pipeline in action!

---
*Built as a Capstone Portfolio Project to demonstrate applied Machine Learning, Explainable AI, and Full-Stack Engineering.*
