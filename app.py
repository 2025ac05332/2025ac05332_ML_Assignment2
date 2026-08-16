# Streamlit App - Machine Learning Assignment 2
# Student ID: 2025AC05332
#
# Features:
#   a. Upload test data (CSV)
#   b. Model selection dropdown
#   c. Display of evaluation metrics
#   d. Confusion matrix
#
# Run locally with:  streamlit run app.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import matthews_corrcoef
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report


st.set_page_config(page_title="ML Assignment 2", layout="wide")

st.title("Breast Cancer Classification - Model Comparison")
st.write("Student ID: 2025AC05332")
st.write("Upload the test data CSV to see how the 5 models perform on it.")


# ---------------------------------------------------------------
# Train all the models
# The @st.cache_resource line means this only runs once, instead of
# retraining every time the user clicks something.
# ---------------------------------------------------------------

@st.cache_resource
def train_models():

    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)

    # malignant = 1 (same as in the assignment code)
    y = 1 - data.target

    # same split as the assignment, so the models never see the test rows
    X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                        test_size=0.3,
                                                        random_state=42,
                                                        stratify=y)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=5000),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
        "kNN": KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes": GaussianNB(),
        "Random Forest (Ensemble)": RandomForestClassifier(n_estimators=100,
                                                           random_state=42),
    }

    for name in models:
        models[name].fit(X_train_scaled, y_train)

    return models, scaler, list(X.columns)


models, scaler, feature_names = train_models()


# ---------------------------------------------------------------
# Feature (a): upload the test data CSV
# ---------------------------------------------------------------

st.header("1. Upload test data")

uploaded_file = st.file_uploader("Upload test_data.csv", type="csv")

if uploaded_file is None:
    st.info("Please upload test_data.csv from the repository to continue.")
    st.stop()

test_df = pd.read_csv(uploaded_file)

if "target" not in test_df.columns:
    st.error("The CSV must contain a column called 'target'.")
    st.stop()

y_test = test_df["target"].values
X_test = test_df[feature_names]
X_test_scaled = scaler.transform(X_test)

st.success("File loaded: " + str(test_df.shape[0]) + " rows, "
           + str(test_df.shape[1] - 1) + " features")

col1, col2 = st.columns(2)
col1.metric("Benign cases (0)", int((y_test == 0).sum()))
col2.metric("Malignant cases (1)", int((y_test == 1).sum()))

with st.expander("Show the uploaded data"):
    st.dataframe(test_df.head(20))


# ---------------------------------------------------------------
# Feature (b): model selection dropdown
# ---------------------------------------------------------------

st.header("2. Select a model")

choice = st.selectbox("Choose a model", list(models.keys()))

model = models[choice]
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]


# ---------------------------------------------------------------
# Feature (c): show the evaluation metrics
# ---------------------------------------------------------------

st.header("3. Evaluation metrics for " + choice)

acc = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
mcc = matthews_corrcoef(y_test, y_pred)

c1, c2, c3 = st.columns(3)
c1.metric("Accuracy", round(acc, 4))
c2.metric("AUC", round(auc, 4))
c3.metric("Precision", round(prec, 4))

c4, c5, c6 = st.columns(3)
c4.metric("Recall", round(rec, 4))
c5.metric("F1 Score", round(f1, 4))
c6.metric("MCC", round(mcc, 4))


# ---------------------------------------------------------------
# Feature (d): confusion matrix and classification report
# ---------------------------------------------------------------

st.header("4. Confusion matrix")

cm = confusion_matrix(y_test, y_pred)

left, right = st.columns(2)

with left:
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Benign", "Malignant"])
    ax.set_yticklabels(["Benign", "Malignant"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=16)
    plt.tight_layout()
    st.pyplot(fig)

with right:
    st.write("**Classification report**")
    report = classification_report(y_test, y_pred,
                                   target_names=["Benign", "Malignant"],
                                   output_dict=True)
    st.dataframe(pd.DataFrame(report).transpose().round(4))
    st.write("Cancers missed (false negatives): **" + str(cm[1][0]) + "**")


# ---------------------------------------------------------------
# All models compared on the uploaded test data
# ---------------------------------------------------------------

st.header("5. All models compared on this test data")

rows = []
for name in models:
    m = models[name]
    p = m.predict(X_test_scaled)
    pr = m.predict_proba(X_test_scaled)[:, 1]
    rows.append({
        "ML Model Name": name,
        "Accuracy": round(accuracy_score(y_test, p), 4),
        "AUC": round(roc_auc_score(y_test, pr), 4),
        "Precision": round(precision_score(y_test, p), 4),
        "Recall": round(recall_score(y_test, p), 4),
        "F1": round(f1_score(y_test, p), 4),
        "MCC": round(matthews_corrcoef(y_test, p), 4),
    })

results = pd.DataFrame(rows)
st.dataframe(results, use_container_width=True)

best = results.loc[results["Recall"].idxmax(), "ML Model Name"]
st.success("Model with the highest recall (fewest missed cancers): " + best)
