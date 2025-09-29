import numpy as np
import pandas as pd
import sklearn as sk
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from data import DataLoader
import matplotlib.pyplot as plt


def plot_prediction_difference(y_test, y_pred):
    """
    graph that shows the difference between the real and predicted prices
    y_test : array with real prices
    y_pred : array with predicted prices
    """
    plt.figure(figsize=(12, 6))
    
    # Plot Real vs Predicted values
    plt.plot(y_test.values, label="Real Prices", color='blue', alpha=0.7)
    plt.plot(y_pred, label="Predicted Prices", color='red', alpha=0.7)
    
    # Set y-axis to show the full range of real prices
    y_min = min(y_test.values.min(), y_pred.min()) - 1
    y_max = max(y_test.values.max(), y_pred.max()) + 1
    plt.ylim(y_min, y_max)
    
    plt.xlabel("Test Samples (Time Order)")
    plt.ylabel("Price ($)")
    plt.title("Real vs Predicted Prices")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()



pd.set_option('display.float_format', '{:.2f}'.format)


# Load Data and raw Data for feature importance
data = DataLoader()
data_raw = data.load_asset(asset="AAAU",folder="etfs")
df = data.process(data_raw)
print(data_raw.describe())
print(df.describe())

# df = data.load_all(folder="etfs")
# print(df.describe())

# assessing the target of the prediction model
X = df.drop(columns=["Target","Date","asset"])
y = df["Target"]

# Data splitting
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# defining Random Forest Model
rf = RandomForestRegressor(n_estimators=100,random_state=42)
rf.fit(X_train,y_train)

y_pred = rf.predict(X_test)

print("MSE:",mean_squared_error(y_test,y_pred))

plot_prediction_difference(y_test, y_pred)
