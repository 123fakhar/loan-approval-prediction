import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from imblearn.over_sampling import SMOTE

df = pd.read_csv("loan_approval_dataset.csv")
df.columns = df.columns.str.strip() 
print(df.info())
print(df.isnull().sum())
print(df["loan_status"].value_counts())
print(df["loan_status"].value_counts(normalize=True))
df = df.dropna(subset=["loan_status"])             
df["loan_status"] = df["loan_status"].str.strip()   
df["loan_status"] = df["loan_status"].map({"Approved": 1, "Rejected": 0})
print("NaNs in target:", df["loan_status"].isnull().sum())
df = pd.get_dummies(df, drop_first=True)
X = df.drop("loan_status", axis=1)
Y = df["loan_status"]
smote = SMOTE(random_state=42)
x_res, y_res = smote.fit_resample(X, Y) 
print("Resampled class distribution:\n", pd.Series(y_res).value_counts())
X_train, X_test, Y_train, Y_test = train_test_split(
    x_res, y_res, test_size=0.2, random_state=42, stratify=y_res
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
model = LogisticRegression(class_weight="balanced", max_iter=1000)
model.fit(X_train, Y_train)
y_pred = model.predict(X_test)
print("Accuracy Score: ", accuracy_score(Y_test, y_pred))
print("Classification Report:\n", classification_report(Y_test, y_pred))
cm = confusion_matrix(Y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Loan Approval Confusion Matrix with SMOTE")
plt.show()
