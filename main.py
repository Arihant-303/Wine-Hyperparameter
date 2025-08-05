import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import seaborn as sns
import matplotlib.pyplot as plt

# # Load dataset
# @st.cache_data
# def load_data():
#     data = pd.read_csv("winequality-red.csv")  # ensure this file is in the same directory
#     return data


data = pd.read_csv("winequality_red_cleaned.csv")

# App title
st.title("🍷 Wine Quality Prediction - ML Hyperparameter Tuning")
st.write("This app predicts the quality of red wine based on various chemical properties.")


# Show dataset
if st.checkbox("Show raw data"):
    st.write(data.head())

# Split data
X = data.drop('quality', axis=1)
y = data['quality']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Sidebar for model selection
st.sidebar.header("Choose a Model")
model_type = st.sidebar.selectbox("Model", ("Decision Tree", "Random Forest", "SVC"))

# Hyperparameters
params = dict()

# if model_type == "Decision Tree":
#     st.sidebar.subheader("Hyperparameters")
#     params['max_depth'] = st.sidebar.slider("Max Depth", 1, 20, 5)
#     params['min_samples_split'] = st.sidebar.slider("Min Samples Split", 2, 10, 2)
#     model = DecisionTreeClassifier(**params, random_state=42)

if model_type == "Decision Tree":
    st.sidebar.subheader("Hyperparameters")

    # Using slider
    params['max_depth'] = st.sidebar.slider("Max Depth", 1, 50, 5)

    # Using number_input
    params['min_samples_split'] = st.sidebar.number_input("Min Samples Split", min_value=2, max_value=20, value=2, step=1)

    # Using selectbox for criterion
    params['criterion'] = st.sidebar.selectbox("Criterion", ["gini", "entropy"])

    # Using radio button for splitter
    params['splitter'] = st.sidebar.radio("Splitter Strategy", ["best", "random"])

    # Now pass params
    model = DecisionTreeClassifier(**params, random_state=42)


elif model_type == "Random Forest":
    st.sidebar.subheader("Hyperparameters")
    params['n_estimators'] = st.sidebar.slider("Number of Trees", 100, 1000, 100, step=100)
    params['max_depth'] = st.sidebar.slider("Max Depth", 1, 20, 5)
    params['min_samples_split'] = st.sidebar.slider("Min Samples Split", 2, 10, 2)
    model = RandomForestClassifier(**params, random_state=42)

elif model_type == "SVC":
    st.sidebar.subheader("Hyperparameters")
    params['C'] = st.sidebar.slider("C (Regularization)", 0.01, 10.0, 1.0)
    params['kernel'] = st.sidebar.selectbox("Kernel", ["linear", "rbf", "poly", "sigmoid"])
    params['gamma'] = st.sidebar.selectbox("Gamma", ["scale", "auto"])
    model = SVC(**params, random_state=42)

# Train model
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Show results
st.subheader("📈 Model Evaluation")
acc = accuracy_score(y_test, y_pred)
st.write(f"**Accuracy:** {acc:.4f}")

st.text("Classification Report:")
st.text(classification_report(y_test, y_pred))

# Confusion matrix
st.subheader("Confusion Matrix")
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
st.pyplot(fig)
