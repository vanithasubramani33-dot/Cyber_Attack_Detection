
# 🛡️ VANET Cyber Attack Detection Using Machine Learning
## 1. Project Overview

VANET Cyber Attack Detection is a Machine Learning-based project designed to identify cyber attacks in Vehicular Ad-hoc Networks (VANETs).

The system analyzes network traffic data and uses a Random Forest classifier to detect normal and malicious network activities.

## 2. Project Objectives

- To analyze VANET network traffic.
- To detect cyber attacks using Machine Learning.
- To classify network activities as normal or attack.
- To improve network security.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Random Forest
- Streamlit
- Matplotlib
- Joblib

## 4. Project Modules

1. Dataset Collection
2. Data Preprocessing
3. Model Training
4. Cyber Attack Detection
5. Model Evaluation
6. Web Dashboard

## 5. Dataset

The project uses VANET network traffic data.

Dataset files include:
- Attack Detection Dataset
- Class Distribution Dataset
- Data Dictionary

## 6. Project Structure

```text
Cyber_Attack_Detection/
├── Dataset/
├── Model/
│   ├── attack_model.pkl
│   └── confusion_matrix.png
├── Notebooks/
│   ├── check_dataset.py
│   ├── train_model.py
│   └── app.py
├── requirements.txt
└── README.md
```

## 7. Setup and Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## 8. How to Run

Train the Machine Learning model:

```bash
python Notebooks/train_model.py
```

Run the Streamlit application:

```bash
streamlit run Notebooks/app.py
```

Open the application in your browser at:

http://localhost:8501

## 9. How It Works

1. The dataset is loaded.
2. Missing values are handled.
3. Categorical features are encoded.
4. The dataset is split into training and testing sets.
5. A Random Forest classifier is trained.
6. The trained model is saved as attack_model.pkl.
7. The Streamlit dashboard predicts cyber attacks from uploaded CSV files.

## 10. Expected Output

- Prediction Results
- Attack Distribution Chart
- Accuracy, Precision, Recall and F1 Score
- Confusion Matrix
- Downloadable Prediction Results
## 🚀 Live Project Demo

[Click Here to Open My Project](https://vanitha-cyber-attack.streamlit.app/)
## 11. Conclusion

This project uses Machine Learning to detect cyber attacks in VANET environments and helps improve vehicular network security.
