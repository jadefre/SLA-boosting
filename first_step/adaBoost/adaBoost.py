# Authors: The scikit-learn developers
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split

rng = np.random.RandomState(1)
X= np.linspace(0, 6, 100)[:, np.newaxis]
y = np.sin(X).ravel() + np.sin(6 * X).ravel() +rng.normal(0, 0.1, X.shape[0])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=1
)

regr = AdaBoostRegressor(
    DecisionTreeRegressor(max_depth=4), n_estimators=300, random_state=rng
)
regr.fit(X_train, y_train)

y_pred = regr.predict(X)

colors = sns.color_palette("colorblind")
plt.figure()
plt.scatter(X_train, y_train, color=colors[0], label="training samples ",linewidths=0.1 )
plt.scatter(X_test, y_test, color=colors[1], label="test samples",linewidths=0.1)
plt.plot( X,y_pred, color=colors[2], label="prediction", linewidth=2)
plt.xlabel("data")
plt.ylabel("target")
plt.title("Boosted Decision Tree Regression")
plt.legend()
plt.show()
"""
#number_of_estimator=[]
max_depth=[]
mae=[]
rmse=[]
Rsquare=[]
for i in range(1,10,1):
    regr = AdaBoostRegressor(
        DecisionTreeRegressor(max_depth=i), n_estimators=300, random_state=rng
    )
    regr.fit(X_train, y_train)
    y_chapeau= regr.predict(X)
    #number_of_estimator.append(i)
    max_depth.append(i)
    
    mae.append(sum(abs(y-y_chapeau))/len(y))
    rmse.append(sum((y-y_chapeau)**2)/len(y))
    Rsquare.append(1-sum((y-y_chapeau)**2)/sum((y-np.mean(y))**2))

plt.figure()
plt.plot(max_depth,mae, label="MAE")
plt.plot(max_depth,rmse, label="RMSE")
plt.plot(max_depth,Rsquare, label="R^2")
plt.xlabel("Max Depth")
plt.ylabel("Error")
plt.title("Errors of the model")
plt.legend()
plt.show()
"""
