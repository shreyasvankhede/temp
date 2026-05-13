# Create an “Academic performance” dataset of students and perform the following
# operations using Python.
# 1. Scan all variables for missing values and inconsistencies. If there are missing
# values and/or inconsistencies, use any of the suitable techniques to deal with them.
# 2. Scan all numeric variables for outliers. If there are outliers, use any of the
# suitable techniques to deal with them.
# 3. Apply data transformations on at least one of the variables. The purpose of
# this transformation should be one of the following reasons: to change the scale for
# better understanding of the variable, to convert a non-linear relation into a linear
# one, or to decrease the skewness and convert the distribution into a normal
# distribution.
# Reason and document your approach properly.


import pandas as pd
import numpy as np
from sklear.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

data = {
    'Name': ['A','B','C','D','E','F','G','H'],
    'Maths': [85, 90, np.nan, 35, 95, 200, 78, 88],
    'Science': [80, 85, 75, 30, np.nan, 95, 70, 82],
    'Attendance': [90, 92, 85, 60, 95, 98, 87, 91]
}

df = pd.DataFrame(data)

print("Original Dataset :")
print(df)

#Missing values

print(df.isnull().sum())

df['Marks'].fillna(df['Marks'].mean(),inplace=True)

#Detect outliers with Z score
z=np.abs(stats.zscore(df["Marks"]))
print(z)

df=df[(z < 3).all(axis=1)]

scaler=MinMaxScaler()

df["Marks_Normalised"]=scaler.fit_transform(df[["Marks"]])

print(df)