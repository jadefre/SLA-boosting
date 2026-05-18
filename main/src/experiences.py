from utils import*


#fichiers
path3c  = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Combined_3M.csv"
path6c  = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Combined_6M.csv"
path9c  = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Combined_9M.csv"
path12c = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Combined_12M.csv"
path15c = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Combined_15M.csv"
path18c = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Combined_18M.csv"
path21c = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Combined_21M.csv"
path24c = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Combined_24M.csv"
path27c = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Combined_27M.csv"
path30c = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Combined_30M.csv"
path33c = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Combined_33M.csv"
pathscombined = [  path12c, path15c, path18c, path21c, path24c, path27c, path30c, path33c]

path3f  = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Fixed_0_3M.csv"
path6f  = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Fixed_0_6M.csv"
path9f  = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Fixed_0_9M.csv"
path12f = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Fixed_0_12M.csv"
path15f = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Fixed_0_15M.csv"
path18f = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Fixed_0_18M.csv"
path21f = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Fixed_0_21M.csv"
path24f = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Fixed_0_24M.csv"
path27f = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS/Fixed_0_27M.csv"
pathsfixed = [path3f, path6f, path9f, path12f, path15f, path18f, path21f, path24f, path27f]

path3fs  = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS_First_Symptoms/Fixed_0_3M.csv"
path6fs  = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS_First_Symptoms/Fixed_0_6M.csv"
path9fs  = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS_First_Symptoms/Fixed_0_9M.csv"
path12fs = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS_First_Symptoms/Fixed_0_12M.csv"
path15fs = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS_First_Symptoms/Fixed_0_15M.csv"
path18fs = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS_First_Symptoms/Fixed_0_18M.csv"
path21fs = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS_First_Symptoms/Fixed_0_21M.csv"
path24fs = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS_First_Symptoms/Fixed_0_24M.csv"
path27fs = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS_First_Symptoms/Fixed_0_27M.csv"
path30fs = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS_First_Symptoms/Fixed_0_30M.csv"
path33fs = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS_First_Symptoms/Fixed_0_33M.csv"
path36fs = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS_First_Symptoms/Fixed_0_36M.csv"
path39fs = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS_First_Symptoms/Fixed_0_39M.csv"
path42fs = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS_First_Symptoms/Fixed_0_42M.csv"
path45fs = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS_First_Symptoms/Fixed_0_45M.csv"
path48fs = "/home/jade/Documents/SLA-boosting/param={'learning_rate': 0.1, 'loss': 'squared_error', 'max_depth': 2, 'n_estimators': 100}Données_PER_V2/ALSFRS_First_Symptoms/Fixed_0_48M.csv"
path51fs = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS_First_Symptoms/Fixed_0_51M.csv"
path54fs = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS_First_Symptoms/Fixed_0_54M.csv"
path57fs = "/home/jade/Documents/SLA-boosting/Données_PER_V2/ALSFRS_First_Symptoms/Fixed_0_57M.csv"
pathsfirstsymptoms = [path3fs, path6fs, path9fs, path12fs, path15fs, path18fs, path21fs,path24fs, path27fs, path30fs, path33fs, path36fs, path39fs, path42fs, path45fs, path48fs, path51fs, path54fs, path57fs]


# Experiences

scores = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2"
}

#adaboost
model_ada = AdaBoostRegressor(
    estimator=DecisionTreeRegressor())

param_ada = {
}
param = {'estimator__max_depth': [5,10,15,40], 
         'learning_rate': [0.01,0.1,1],
           'loss': ["linear", "square", "exponential"],
           'n_estimators': [50,100,200,300]}


save_res("adaboost_fixed", "fixed", pathsfixed, param=param_ada, scores=scores,boost=model_ada)
save_res("adaboost_combined", "combined", pathscombined, param=param_ada, scores=scores,boost=model_ada)
save_res("adaboost_firstsymptoms", "first_symptoms", pathsfirstsymptoms,  param=param_ada, scores=scores,boost=model_ada)

#gradientboosting


param_grad = {
    "n_estimators": [50,100,200,300],
    "max_depth": [5, 10, 15,40],
    "loss": ["absolute_error", "squared_error"],
    "learning_rate": [0.01, 0.1, 1]
}


model_grad= GradientBoostingRegressor()


save_res("gradboost_fixed", "fixed", pathsfixed, param=param_grad, scores=scores,boost=model_grad)
save_res("gradboost_combined", "combined", pathscombined, param=param_grad, scores=scores,boost=model_grad)
save_res("gradboost_firstsymptoms", "first_symptoms", pathsfirstsymptoms,  param=param_grad, scores=scores,boost=model_grad)

#xgboost
model_xgb= XGBRegressor()

param_xgb = {
    "n_estimators": [50, 100, 200, 300],
    "max_depth": [5, 10, 15,40],
    "learning_rate": [ 0.01,0.1,1],
    "objective": ["reg:absoluteerror", "reg:squarederror"]
}


save_res("xgb_fixed", "fixed", pathsfixed, param=param_xgb, scores=scores,boost=model_xgb)
save_res("xgb_combined", "combined", pathscombined, param=param_xgb, scores=scores,boost=model_xgb)
save_res("xgb_firstsymptoms", "first_symptoms", pathsfirstsymptoms,  param=param_xgb, scores=scores,boost=model_xgb)

