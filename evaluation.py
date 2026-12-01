
import numpy as np
import pandas as pd
from sksurv.metrics import (
    concordance_index_censored,
    concordance_index_ipcw,
    integrated_brier_score,
    cumulative_dynamic_auc
)
from typing import  Dict, Any

from models import   LocalModel, FederatedRandomSurvivalForest, FedSurfModel
from utils import time_calc, predict_survival_outputs

def metrics(y_train, y_test, X_test, model, times):
    print("Evaluating metrics...")
    print(len(y_test), len(X_test))
    survival, cumulative_hazard, risk = predict_survival_outputs(
        X=X_test,
        model=model,
        times=times
    )

    def evaluate_metric(name, calculation):
        try:
            return calculation()
        except ValueError as exc:
            print(f"{name} failed: {exc!r}")
            return np.nan

    return (
        evaluate_metric(
            "C-Index",
            lambda: concordance_index_censored(
                y_test["event"], y_test["time"], risk
            )[0],
        ),
        evaluate_metric(
            "C-Index IPCW",
            lambda: concordance_index_ipcw(
                y_train, y_test, risk, tau=y_train["time"].max()
            )[0],
        ),
        evaluate_metric(
            "IBS",
            lambda: integrated_brier_score(
                y_train, y_test, survival, times
            ),
        ),
        evaluate_metric(
            "AUC",
            lambda: cumulative_dynamic_auc(
                y_train, y_test, cumulative_hazard, times
            )[1],
        ),
    )

def eval(
        target_site: Dict[str, pd.DataFrame],
        aux_sites: Dict[str, Dict[str, Any]],
        model_name: str= 'RSF-Tar',  # RSF-Agg, FedPRF, FedSurf, FTRSF
        param_grid={
                     'randomsurvivalforest__n_estimators': [50, 100,200],
                     'randomsurvivalforest__max_depth': [5,10, None],
                     'randomsurvivalforest__min_samples_split': [2,10],
                     'randomsurvivalforest__min_samples_leaf': [1,5]
                     },
        cv: int = 5,
        n_jobs: int = 1,
        pseudo_feature_sensitivity_analysis= None,
        transfer_risk_scenario = None, # None, "target_only","compatible", "conflicting".
        random_state: int = 1773,
        use_scaler: bool = False,
        num_time_points_train: int = 10,
        ):

    train_times = time_calc(
        target_site= target_site, 
        aux_sites= aux_sites, 
        num_time_points = num_time_points_train, 
        type='train'
        )
    test_times, y_test_eval = time_calc(
            target_site=target_site,
            aux_sites=aux_sites,
            num_time_points=100,
            type="test"
            )
    
    ###########################################################################################################################
    # RSF-Tar ##############################################################################################################
    ###########################################################################################################################


    if model_name == 'RSF-Tar':

        RSF_Target= LocalModel(X_train= target_site['X_train'], 
                   y_train = target_site['y_train'],
                   param_grid= param_grid,
                   cv= cv,
                   n_jobs= n_jobs,
                   random_state= random_state,
                   use_scaler= use_scaler
                   )        
        c_index, c_index_ipcw, ibs, auc= metrics(
            y_train= target_site['y_train'], 
            y_test =y_test_eval,
            X_test= target_site['X_test'], 
            model = RSF_Target,
            times= test_times
            )


    ###########################################################################################################################
    # RSF-Agg #################################################################################################################
    ###########################################################################################################################


    elif model_name == 'RSF-Agg':
        
        X_train_list = [target_site['X_train']]
        y_train_list = [target_site['y_train']]

        for i in range(1, len(aux_sites) + 1):
            site_key = f"site_{i}"
            X_train_list.append(aux_sites[site_key]['X'])
            y_train_list.append(aux_sites[site_key]['y'])

        X_train_agg = np.concatenate(X_train_list, axis=0)
        y_train_agg = np.concatenate(y_train_list, axis=0)

        
        RSF_Agg= LocalModel(X_train= X_train_agg, 
                   y_train = y_train_agg,
                   param_grid= param_grid,
                   cv= cv,
                   n_jobs= n_jobs,
                   random_state= random_state,
                   use_scaler= use_scaler
                   )
        


        c_index, c_index_ipcw, ibs, auc= metrics(
            y_train= y_train_agg, 
            y_test =y_test_eval,
            X_test= target_site['X_test'], 
            model = RSF_Agg,
            times= test_times
            )

    ###########################################################################################################################
    # FedSurf Model ###########################################################################################################
    ###########################################################################################################################
        
    elif model_name== 'FedSurf':

        FedSurf = FedSurfModel(target_site=target_site,
                        aux_sites= aux_sites,
                        n_jobs= n_jobs,
                        random_state=random_state)
        
        
        c_index, c_index_ipcw, ibs, auc= metrics(
            y_train= target_site['y_train'], 
            y_test = y_test_eval,
            X_test= target_site['X_test'], 
            model = FedSurf,
            times= test_times
            )
        
    ###########################################################################################################################
    # FTRSF Model #############################################################################################################
    ###########################################################################################################################
    elif model_name == 'FTRSF':
        FTRSF, X_test_aug= FederatedRandomSurvivalForest(target_site=target_site, 
                                                         aux_sites=aux_sites,
                                                         train_times= train_times,
                                                         param_grid= param_grid,
                                                         cv= cv,
                                                         n_jobs= n_jobs,
                                                         pseudo_feature_sensitivity_analysis=pseudo_feature_sensitivity_analysis,
                                                         transfer_risk_scenario= transfer_risk_scenario,
                                                         random_state= random_state,
                                                         use_scaler= use_scaler
                                                         )

        c_index, c_index_ipcw, ibs, auc= metrics(
            y_train= target_site['y_train'], 
            y_test = y_test_eval,
            X_test= X_test_aug, 
            model = FTRSF,
            times= test_times
            )

    else:
        raise ValueError(f"Unsupported model name: {model_name}, model name must be one of these: ", "'{'RSF-Tar, RSF-Agg, FedSurf, FTRSF'}'")
    
    return c_index, c_index_ipcw, ibs, auc


def experiment_eval(
        target_site: Dict[str, pd.DataFrame],
        aux_sites: Dict[str, Dict[str, Any]],
        model_name: str= 'RSF-Tar',  # RSF-Agg, FedSurf, FTRSF
        param_grid= {
                     'randomsurvivalforest__n_estimators': [50, 100,200],
                     'randomsurvivalforest__max_depth': [5,10, None],
                     'randomsurvivalforest__min_samples_split': [2,10],
                     'randomsurvivalforest__min_samples_leaf': [1,5]
                     },
        cv: int = 5,
        n_jobs: int = 1,
        pseudo_feature_sensitivity_analysis= None,
        transfer_risk_scenario= None, # None, "target_only","compatible", "conflicting".
        random_state: int = 1773,
        use_scaler: bool = False,
        num_time_points_train: int = 100
):
    print(transfer_risk_scenario)
    c_index, c_index_ipcw, ibs, auc = eval(
        target_site= target_site,
        aux_sites= aux_sites,
        model_name= model_name,
        param_grid= param_grid,
        cv= cv,
        n_jobs= n_jobs,
        random_state= random_state,
        pseudo_feature_sensitivity_analysis=pseudo_feature_sensitivity_analysis,
        transfer_risk_scenario= transfer_risk_scenario,
        use_scaler= use_scaler,
        num_time_points_train= num_time_points_train
        )
    
    results = {'C-Index': [c_index], 'C-Index IPCW': [c_index_ipcw], 'IBS': [ibs], 'AUC': [auc]}
    return results