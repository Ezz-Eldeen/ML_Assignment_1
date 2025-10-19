import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn



cali_houses = 'Z:/Downloads/College/Term 7/Machine Learning Practicing/Assignment1/California_Houses/California_Houses.csv' 

df = pd.read_csv(cali_houses)

# df.head()
        
        
        
feautures= [
    "Median_Income", "Median_Age", "Tot_Rooms", "Tot_Bedrooms", 
    "Population", "Households", "Latitude", "Longitude", 
    "Distance_to_coast", "Distance_to_LA", "Distance_to_SanDiego", 
    "Distance_to_SanJose", "Distance_to_SanFrancisco"
]
X = df[feautures].to_numpy()
Y =df["Median_House_Value"].values.reshape(-1,1) # The reshape fn reshapes the Y values to a column, it usually takes the (rows, columns)
                                                    # So I'm just telling it to make it "1" column with "-1" rows i.e.(no rows)

# I couldn't find an easy way to split the data without sci-kit learn. 

# First into 70-30
X_train, X_temp, Y_train, Y_temp = sklearn.train_test_split(X, Y, test_size=0.3, random_state=42)
# Then we'll split the 30% to 15% and 15%
X_val, X_test, Y_val, Y_test = sklearn.train_test_split(X_temp, Y_temp, test_size=0.5, random_state=42)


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