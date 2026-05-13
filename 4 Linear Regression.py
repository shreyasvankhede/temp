# Create a Linear Regression Model using Python/R to predict home prices using Boston
# Housing Dataset (https://www.kaggle.com/c/boston-housing). The Boston Housing dataset
# contains information about various houses in Boston through different parameters. There
# are 506 samples and 14 feature variables in this dataset.
# The objective is to predict the value of prices of the house using the given features.


import pandas as pd
from sklearn.linear_model import LinearRegression
from sklear.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,r2_score

model=LinearRegression()
df=pd.read_csv("house_price.csv")

print(df.head())

X=df.drop("MEDV",axis=1)
y=df['MEDV']

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model.fit(X_train,y_train)

y_pred=model.predict(X_test)

print(mean_squared_error(y_pred,y_test))

print(r2_score(y_pred,y_test))

