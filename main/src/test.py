import pandas as pd
import numpy as np
#fichiers

path3f  = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Fixed_0_3M.csv"
path6f  = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Fixed_0_6M.csv"
path9f  = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Fixed_0_9M.csv"
path12f = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Fixed_0_12M.csv"
path15f = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Fixed_0_15M.csv"
path18f = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Fixed_0_18M.csv"
path21f = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Fixed_0_21M.csv"
path24f = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Fixed_0_24M.csv"
path27f = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Fixed_0_27M.csv"
pathsfixed = [path12f]
for df_path in pathsfixed:
    df=pd.read_csv(df_path)

    dfclear= df.dropna(axis=1, thresh=0.8*len(df))
    dfclear= dfclear.dropna()

    X= dfclear.iloc[:, 1:-1].values
    y= dfclear.iloc[:, -1].values

    from sklearn.model_selection import train_test_split

    X_train, X_test,y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    from sklearn.metrics import mean_absolute_error, mean_squared_error,r2_score
    from xgboost import XGBRegressor

    model = XGBRegressor(objective='reg:squarederror', n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae= mean_absolute_error(y_test, y_pred)
    rmse=np.sqrt(mean_squared_error(y_test, y_pred))
    r2= r2_score(y_test, y_pred)
    print ( f"MAE: {mae}, RMSE: {rmse}, R2: {r2}" )


"""param_xgb = {
    "n_estimators": [50, 100, 200, 300],
    "max_depth": [5, 10, 15],
    "learning_rate": [0.01, 0.1, 1],
    "objective": ["reg:absoluteerror", "reg:squarederror"],
    "min_child_weight": [1, 5, 10]
}"""