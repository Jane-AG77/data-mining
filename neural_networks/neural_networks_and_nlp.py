"""
Neural Networks and Natural Language Processing
Academic project completed during CSCI 307: Data Mining at the College of the Holy Cross, 2025.

Key concepts: Neural networks, natural language processing, transformer embeddings, 
hyperparameters, nonlinear regression, classification, and model evaluation.

The initial regression framework and dataset loading
code were provided by Professor Mohsin.
"""

import numpy as np
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier

#Code given by Professor Mohsin
samples = 100


x = np.linspace(0, 10, samples)
z = x + np.sin(2*x)
y = z.copy()

# divide the indices into train and test indices
indices = np.arange(len(y))
indices_train, indices_test = train_test_split(indices, random_state=1, test_size = 0.5)

# only add random noise to the training set
y[indices_train] += np.random.random(size = len(indices_train))


X = np.reshape(x, (len(x), 1))
X_train, X_test, y_train, y_test = X[indices_train], X[indices_test], y[indices_train], y[indices_test]

#template code for hyperparameters given by Professor Mohsin, edited by Jane Gargano
regr = MLPRegressor(alpha = 0, learning_rate_init = .0001, max_iter = 10000000, activation = 'tanh', hidden_layer_sizes = (8, 8), tol = .0000000001)
regr.fit(X_train, y_train)

#Code below given by Professor Mohsin
y_pred = regr.predict(X_train)
y_predT = regr.predict(X_test)
train_mse = mean_squared_error(y_train, y_pred)
test_mse = mean_squared_error(y_test, y_predT)
plt.scatter(X_train, y_train)
plt.scatter(X_train, y_pred)
plt.show()

print("Neural Network Regression:")
print(f"Training MSE: {train_mse:.4f}")
print(f"Testing MSE: {test_mse:.4f}")

#below code for df, dftest, and model written by Professor Mohsin
# download the dataset
# check documentation here to learn more: https://huggingface.co/datasets/stanfordnlp/imdb
splits = {'train': 'plain_text/train-00000-of-00001.parquet', 
          'test': 'plain_text/test-00000-of-00001.parquet', 
          'unsupervised': 'plain_text/unsupervised-00000-of-00001.parquet'}
# df contains the training set as a pandas dataframe
df = pd.read_parquet("hf://datasets/stanfordnlp/imdb/" + splits["train"])
# dftest contains the test set as a pandas dataframe
dftest = pd.read_parquet("hf://datasets/stanfordnlp/imdb/" + splits["test"])
model = SentenceTransformer("all-MiniLM-L6-v2")

# Initialize review length subsets
five = pd.DataFrame()
seven = pd.DataFrame()
nine = pd.DataFrame()
eleven = pd.DataFrame()
thirteen = pd.DataFrame()
fifteen = pd.DataFrame()

lengthVector = df['text'].str.len()
df['embedding'] = list(model.encode(df['text'].tolist()))


for i in range(0, len(df)):
    length = lengthVector[i]
    if(length <= 500):
        five = pd.concat([five, df.iloc[[i]]], ignore_index = True)
    if(length <= 700):
        seven = pd.concat([seven, df.iloc[[i]]], ignore_index = True)
    if(length <= 900):
        nine = pd.concat([nine, df.iloc[[i]]], ignore_index = True)
    if(length <= 1100):
        eleven = pd.concat([eleven, df.iloc[[i]]], ignore_index = True)
    if(length <= 1300):
        thirteen = pd.concat([thirteen, df.iloc[[i]]], ignore_index = True)
    if(length <= 1500):
        fifteen = pd.concat([fifteen, df.iloc[[i]]], ignore_index = True)

myList = [five, seven, nine, eleven, thirteen, fifteen, df]
accuracyList = [0, 0, 0, 0, 0, 0, 0]
accuracyListMLP = [0, 0, 0, 0, 0, 0, 0]
curIndex = 0

#train and test using SGDClassifier and MLPClassifier
for dfF in myList:
    print(f"Number of reviews: {len(dfF)}")
    texts = dfF['text'].tolist()
    response = dfF['label'].values
    embeddings = np.stack(dfF['embedding'].values)
    indices = np.arange(len(texts))
    indices_train, indices_test = train_test_split(indices, random_state=1, test_size = 0.5)
    X_train, X_test, y_train, y_test = embeddings[indices_train], embeddings[indices_test], response[indices_train], response[indices_test]
    regr = SGDClassifier()
    regr.fit(X_train, y_train)
    y_predT = regr.predict(X_test)
    accuracy = accuracy_score(y_test, y_predT)
    print(f"SGDClassifier accuracy: {accuracy:.4f}")
    accuracyList[curIndex] = accuracy

    regrAgain = MLPClassifier(learning_rate_init = .001, max_iter = 500, activation = 'tanh', hidden_layer_sizes = (8,8), tol = .0000000001)
    regrAgain.fit(X_train, y_train)
    y_predAgain = regrAgain.predict(X_test)
    accuracyAgain = accuracy_score(y_test, y_predAgain)
    accuracyListMLP[curIndex] = accuracyAgain
    print(f"MLPClassifier accuracy: {accuracyAgain:.4f}")

    curIndex = curIndex + 1

#plot figure showing differences in accuracy
plt.figure()
x = ["500", "700", "900", "1100", "1300", "1500", "All"]
plt.plot(x,accuracyList, label = "SGDClassifier")
plt.plot(x,accuracyListMLP, label = "MLPClassifier")

plt.xlabel("Maximum Review Length (Characters)")
plt.ylabel("Classification Accuracy")
plt.title("Sentiment Classification Performance by Review Length")
plt.legend()
plt.show()
