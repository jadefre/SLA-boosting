import matplotlib.pyplot as plt
import pandas as pd

paths={
"path_ada_fixed":"/home/jade/Documents/SLA-boosting/main/results/adaboost_fixed.xlsx",
"path_ada_comb":"/home/jade/Documents/SLA-boosting/main/results/adaboost_combined.xlsx",
"path_ada_fs":"/home/jade/Documents/SLA-boosting/main/results/adaboost_firstsymptoms.xlsx",
"path_grad_fixed":"/home/jade/Documents/SLA-boosting/main/results/gradboost_fixed.xlsx",
"path_grad_comb":"/home/jade/Documents/SLA-boosting/main/results/gradboost_combined.xlsx",
"path_grad_fs":"/home/jade/Documents/SLA-boosting/main/results/gradboost_firstsymptoms.xlsx",
"path_xgb_fixed":"/home/jade/Documents/SLA-boosting/main/results/xgb_fixed.xlsx",
"path_xgb_comb":"/home/jade/Documents/SLA-boosting/main/results/xgb_combined.xlsx",
"path_xgb_fs":"/home/jade/Documents/SLA-boosting/main/results/xgb_firstsymptoms.xlsx"
}

import matplotlib.pyplot as plt
import pandas as pd



def extract(df, metric):
    x = df["nb de lignes"]*df["nb de colonnes"]
    y = df[metric]
    return x, y



def compare(paths , metric):
    plt.figure()
    colors = {
        "path_ada_fixed": "blue",
        "path_ada_comb": "lightblue",
        "path_ada_fs": "purple",
        "path_grad_fixed": "red",
        "path_grad_comb": "orange",
        "path_grad_fs": "pink",
         "path_xgb_fixed": "green",
        "path_xgb_comb": "lightgreen",
        "path_xgb_fs": "cyan"
    }
    for index,path in paths.items():
        df = pd.read_excel(path)

        x, y = extract(df, metric)
        print(min(y),max(y))
        label = f"{index[5:]}"
        plt.plot(x, y, label=label, marker='o',color=colors[index])

  
    plt.xlabel("Intervalle")
    plt.ylabel(metric)
    plt.title(f"{metric} for each model")
    plt.legend()
    plt.show()

compare(paths, "MAE")
compare(paths, "RMSE")  
compare(paths, "R2")




