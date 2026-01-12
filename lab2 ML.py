import pandas as pd
import numpy as np
def loading(filename):
    data = pd.read_excel(filename, sheet_name="purchase data")
    X = data[["candies (#)", "mangoes (Kg)", "milk packets (#)"]].values
    y = data["payment (rs)"].values
    return X, y, data
def matrix_cal(matrix):
   
    return np.linalg.matrix_rank(matrix)


def pseudoinverse_cost(X, y):
   
    X_pseudo_inverse = np.linalg.pinv(X)
    cost_vector = X_pseudo_inverse @ y
    return cost_vector



def main():
    filename = "Lab Session Data.xlsx"
    X, y, purchase_data = loading(filename)
    print("dimension of vector :", X.shape[1])
    print("no of vector", X.shape[0])
    print(" rank of the feature  matrix:", matrix_cal(X))
    print("price of  products :",pseudoinverse_cost(X, y))

    