import numpy as np
import pandas as pd
from sklearn.model_selection import  GridSearchCV, GroupKFold
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error



def grid(train, param, scores,model):
    print("gridsearch testing")
    groups = train["subject_id"]

    grid = GridSearchCV(
        model,
        param_grid=param,
        scoring=scores,
        refit="mae",
        cv=GroupKFold(n_splits=5),
        n_jobs=-1
    )
    X_train=train.iloc[:, 1:-1]#on enlève la premiere colone (id) et la dernière (cible)
    y_train=train.iloc[:, -1]
    grid.fit(X_train, y_train, groups=groups)
    print(f"Best parameters: {grid.best_params_}")
    return grid.best_params_, grid.best_estimator_




def learn(model, train, test):
    print("learning started")
    X_train=train.iloc[:, 1:-1]#on enlève la premiere colone (id) et la dernière (cible)
    y_train=train.iloc[:, -1]       
    X_test=test.iloc[:, 1:-1]
    y_test=test.iloc[:, -1]
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    print(f"MAE: {mae} | RMSE: {rmse} | R²: {r2}")
    return mae, rmse, r2
