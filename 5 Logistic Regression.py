# Data Analytics II
# 1. Implement logistic regression using Python/R to perform
# classification on Social_Network_Ads.csv dataset.
# 2. Compute Confusion matrix to find TP, FP, TN, FN, Accuracy, Error rate, Precision,
# Recall on the given dataset.

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix,accuracy_score,precision_score,recall_score

df=pd.read_csv("SocialMedia.csv")

X = df[['Age', 'EstimatedSalary']]
y = df['Purchased']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0
)

# Feature Scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Logistic Regression Model
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

cm=confusion_matrix(y_test,y_pred)

ac=accuracy_score(y_test,y_pred)

TP, FP, TN, FN=cm.ravel()

error_rate=1-ac

precision=precision_score(y_pred,y_test)
recall=recall_score(y_pred,y_test)

