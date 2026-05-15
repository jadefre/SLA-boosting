# dépendances
import os
from xml.parsers.expat import model
import matplotlib.pyplot as plt
from boost import *
import pandas as pd
import numpy as np
from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split, GroupKFold, GridSearchCV
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

# Fonctions
def preprocess(path, median=False):
    print("preprocessing")
    df = pd.read_csv(path)
    df_sorted = df.sort_values(by="subject_id")  #pour éviter de mettre trop souvent les même patients dans train et test
    rng = np.random.RandomState(1)
    train, test = train_test_split(
        df_sorted,
        test_size=0.3,
        random_state=rng,
        shuffle=False
    )

    if median:
        med = train.median()
        train = train.fillna(med)
        test = test.fillna(med)

    train_good_columns = train.dropna(axis=1, thresh=0.8 * len(train))
    good_columns = train_good_columns.columns
    train_full = train_good_columns.dropna()


    test_good_columns = test[good_columns]
    test_full = test_good_columns.dropna()


    nblignes = len(train_full) + len(test_full)
    nbcol = len(good_columns) - 2

    print(f"nb de lignes : {nblignes} | nb de colonnes : {nbcol}")
    return train_full,test_full, nblignes, nbcol




def process(path, median=False, param=None, scores=None, boost=XGBRegressor):
    print("processing")
    train,test, nblignes, nbcol = preprocess(path, median)

    if nblignes <= 200:
        print(f"Pas assez de données : {path}")
        return -1, -1, -1, nblignes, nbcol, None

    best_param, best_model = param , boost #grid(train, param, scores,boost)

    mae, rmse, r2 = learn(best_model, train, test)

    return mae, rmse, r2, nblignes, nbcol, best_param

def process_iter(path, nb_iter=5, median=False, param=None, scores=None, boost=XGBRegressor): #à utiliser si un résultat est outlier
   
    train,test, nblignes, nbcol = preprocess(path, median)


    if nblignes <= 200:
        print(f"Pas assez de données : {path}")
        return -1, -1, -1, nblignes, nbcol, None

    best_param, best_model = param, boost #grid(train, param, scores,boost)

    mae_list, rmse_list, r2_list = [], [], []

    for i in range(5):
        best_param.update({"random_state": 1 + i})

        best_model.set_params(**best_param)

        mae, rmse, r2 = learn(
            best_model,
            train,
            test
        )

        mae_list.append(mae)
        rmse_list.append(rmse)
        r2_list.append(r2)
    res = {
        "MAE_median": np.median(mae_list),
        "MAE_ecart_type": np.std(mae_list),
        "RMSE_median": np.median(rmse_list),
        "RMSE_ecart_type": np.std(rmse_list),
        "R2_median": np.median(r2_list),
        "R2_ecart_type": np.std(r2_list)
    }
    print(res)
    return mae_list, rmse_list, r2_list, nblignes, nbcol, best_param

def add_res(intervalle, data_type, path, median=False, param=None, scores=None, tab=[], boost=XGBRegressor):
    print("new file")
    mae, rmse, r2, nblignes, nbcol, best_param = process_iter(path,5, median, param, scores, boost)
    if mae == -1:
        return tab
    res = {
        "intervalle": intervalle,
        "data_type": data_type,
        "nb de lignes": nblignes,
        "nb de colonnes": nbcol,
        "imputation": "median" if median else "drop",
        "paramètres": best_param,
        "MAE_median": np.median(mae),
        "MAE_ecart_type": np.std(mae),
        "RMSE_median": np.median(rmse),
        "RMSE_ecart_type": np.std(rmse),
        "R2_median": np.median(r2),
        "R2_ecart_type": np.std(r2)
    
    }
    print(res)
    tab.append(res)
    return tab



def save_res(title, data_type, paths,  param=None, scores=None,boost=XGBRegressor):
    print("new experience")
    tab = []
   
    for i, path in enumerate(paths):
        intervalle = (i + 1) * 3
        tab = add_res(intervalle, data_type, path, False, param, scores, tab, boost)

    print(tab)
    if not tab:
        print("no res")
        return None
        
    df = pd.DataFrame(tab)
    print("data loaded")
    output_dir = "/home/jade/Documents/SLA-boosting/main/resultsrap"
    os.makedirs(output_dir, exist_ok=True)
    output_path=os.path.join(output_dir, f"{title}.xlsx")
    df.to_excel(output_path, index=False)
    print("Excel sauvegardé")

def best_features(path,boost,param,n=20): # à utiliser sur le meilleur modèle et le meilleur fichier
    model = boost.set_params(**param)
    train, _, _, _ = preprocess(path)
    X_train = train.iloc[:, 1:-1]  # on enlève la premiere colone (id) et la dernière (cible)
    y_train = train.iloc[:, -1]
    model.fit(X_train, y_train)
    importance=model.feature_importances_

    importance_df = pd.DataFrame({
        'Feature': X_train.columns,
        'Importance': importance,
    }).sort_values(by='Importance', ascending=False)

    plt.figure(figsize=(10, 8))
    plt.barh(
        importance_df['Feature'].head(n)[::-1],
        importance_df['Importance'].head(n)[::-1],
        color='skyblue'
    )
    plt.xlabel('Importance Score')
    plt.title(f'Top {n} Feature Importance')
    plt.tight_layout()
    plt.show()
    print (       "\n", importance_df.head(10)
    )




