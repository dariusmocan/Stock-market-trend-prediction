import numpy as np
import pandas as pd
import sklearn as sk
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from data import DataLoader

pd.set_option('display.float_format', '{:.2f}'.format)
data = DataLoader()
df = data.load_asset(asset="AAAU",folder="etfs")
print(df.describe())

df = data.process(df)
print(df.describe())

# df = data.load_all(folder="etfs")
# print(df.describe())

# df = pd.read_csv("../data/etfs/AAAU.csv")
# print(df.describe())

X = df.drop(columns=["Target","Date","asset"])
y = df["Target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf = RandomForestRegressor(n_estimators=100,random_state=42)
rf.fit(X_train,y_train)

y_pred = rf.predict(X_test)

print("MSE:",mean_squared_error(y_test,y_pred))
print(y_pred)
