"""
Linear Regression using Stochastic Gradient Descent
Academic project completed during CSCI307: Data Mining at College of the Holy Cross, 2025

Investigates effects of training dataset size and learning rate on regression model performance using California Housing dataset. 

Key concepts: Feature standardization, stochastic gradient descent, hyperparameters, mean squared error, model training and evaluation

The initial SGDRegressor setup was provided by Professor Mohsin.
"""
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_squared_error

# get dataset
data = fetch_california_housing()
X, y = data.data, data.target

#split into training and testing datasets (80/20 split)
X_train, X_test, y_train_Big, y_test_Big = train_test_split(X, y, test_size = 0.2, random_state=42)

#normalize data
scaler = StandardScaler()
X_train_Big = scaler.fit_transform(X_train)
X_test_Big = scaler.transform(X_test)

#Six lines below written by Professor Mohsin
sgd_reg = SGDRegressor()
sgd_reg.fit(X_train_Big, y_train_Big)
train_mse = mean_squared_error(y_train_Big, sgd_reg.predict(X_train_Big))
test_mse = mean_squared_error(y_test_Big, sgd_reg.predict(X_test_Big))
print("80% Training Data:")
print(f"Training MSE: {train_mse:.4f}")
print(f"Testing MSE: {test_mse:.4f}")

#split into smaller training data set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.8, random_state=42)

#normalize data
scaler = StandardScaler()
X_train_Small = scaler.fit_transform(X_train)
X_test_Small = scaler.transform(X_test)

#set up SGDRegressor for smaller training data set and print MSE
gd_reg = SGDRegressor()
gd_reg.fit(X_train_Small, y_train)
train_mse = mean_squared_error(y_train, gd_reg.predict(X_train_Small))
test_mse = mean_squared_error(y_test, gd_reg.predict(X_test_Small))
print("\n20% Training Data")
print(f"Training MSE: {train_mse:.4f}")
print(f"Testing MSE: {test_mse:.4f}")


#Utilize various learning rates
learning_rates = [1e-5, 1e-4, 1e-3, 1e-2]

print("\nLearning Rate Comparison")
#Loop through and train SGDRegressor using different learning rates
for eta in learning_rates:
    sgd_reg = SGDRegressor(learning_rate = 'constant', eta0 = eta)
    sgd_reg.fit(X_train_Big, y_train_Big)
    train_mse = mean_squared_error(y_train_Big, sgd_reg.predict(X_train_Big))
    test_mse = mean_squared_error(y_test_Big, sgd_reg.predict(X_test_Big))
    print(f"eta0: {eta}")
    print(f"Training MSE: {train_mse:.4f}")
    print(f"Testing MSE: {test_mse:.4f}")

# I googled and got results using Google's AI Overview for the following questions:
# How to use StandardScaler: 
#   Got scaler = StandardScaler(), fit_transform() and transform()
#   lines 31 - 33 (modified from Linear Regression and more.ipynb)
