import numpy as np
import pandas as pd
import matplotlib.pyplot as plt



cali_houses = 'Z:/Downloads/College/Term 7/Machine Learning Practicing/Assignment1/California_Houses/California_Houses.csv' 

df = pd.read_csv(cali_houses)

input_columns = [
df["Median_Income"].values.reshape(-1,1), 
df["Median_Age"].values.reshape(-1,1),
df["Tot_Rooms"].values.reshape(-1,1), 
df["Tot_Bedrooms"].values.reshape(-1,1), 
df["Population"].values.reshape(-1,1), 
df["Households"].values.reshape(-1,1), 
df["Latitude"].values.reshape(-1,1), 
df["Longitude"].values.reshape(-1,1), 
df["Distance_to_coast"].values.reshape(-1,1), 
df["Distance_to_LA"].values.reshape(-1,1), 
df["Distance_to_SanDiego"].values.reshape(-1,1), 
df["Distance_to_SanJose"].values.reshape(-1,1), 
df["Distance_to_SanFrancisco"].values.reshape(-1,1)]

Y =df["Median_House_Value"].values.reshape(-1,1) 
 
df.head()

class Linear_Regression():

    # Initiating the parameters.
    def __init__(self, learning_rate, no_of_itr):
        self.learning_rate = learning_rate
        self.no_of_itr = no_of_itr

    def fit(self, X, Y):

        # No. of training examples and no. of features.
        self.m, self.n = X.shape     # Number of rows and columns
        # Initiating the weight and bias
        self.w = np.zeros((self.n, 1))
        self.b = 0
        self.X = X
        self.Y = Y

        # Implementing the gradient descent.
        for i in range(self.no_of_itr):
            self.update_weigths()

    def update_weigths(self):
        Y_prediction = self.predict(self.X)

        # Calculating gradients
        dw = -(self.X.T).dot(self.Y - Y_prediction)/self.m

        db = -np.sum(self.Y - Y_prediction)/self.m

        # Updating weights
        self.w = self.w - self.learning_rate * dw
        self.b = self.b - self.learning_rate * db

    def predict(self, X):
        return X.dot(self.w) + self.b

    def print_weights(self):
        print('Weights for the respective features are :')
        print(self.w)
        print()

        print('Bias value for the regression is ', self.b)