import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.preprocessing import MinMaxScaler
from sksurv.ensemble import RandomSurvivalForest
from typing import Dict, Any
import copy
from joblib import Parallel, delayed

###########################################################################################################################
# RSF-Target and RSF-Agg ##################################################################################################
###########################################################################################################################

def LocalModel(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    param_grid = None,
    cv: int = 5,
    random_state: int = 1773,
    n_jobs: int = -1,
    use_scaler: bool = False
) -> Pipeline:
    
    print(f"Training LocalModel with {len(X_train)} samples and {X_train.shape[1]} features.")
    steps = []
    if use_scaler:
        steps.append(MinMaxScaler())

    steps.append(RandomSurvivalForest(random_state=random_state))

    pipe = make_pipeline(*steps)
    cv_strategy = StratifiedKFold(
            n_splits=cv,
            shuffle=True,
            random_state=random_state)
    
    stratified_cv = [(train, test) for train, test in cv_strategy.split(X_train, y_train['event'])]

    gridsearch = GridSearchCV(estimator=pipe, param_grid=param_grid, cv= stratified_cv, n_jobs=n_jobs,pre_dispatch="n_jobs").fit(X_train, y_train)
    model = gridsearch.best_estimator_.named_steps['randomsurvivalforest']
    return model
        

###########################################################################################################################
# FTRSF Model #############################################################################################################
###########################################################################################################################

def FederatedRandomSurvivalForest(
    target_site: Dict[str, pd.DataFrame],
    aux_sites: Dict[str, Dict[str, Any]],
    train_times: np.ndarray,
    param_grid=None,
    cv: int = 5,
    random_state: int = 1773,
    use_scaler: bool = False,
    pseudo_feature_sensitivity_analysis = None,
    transfer_risk_scenario = None, # None, "target_only","compatible", "conflicting".
    n_jobs: int = -1,
) -> Pipeline:

    def X_augment(
        X,
        predictions: dict,
        transfer_risk_scenario = None, # None, "target_only","compatible", "conflicting".
                  ) -> pd.DataFrame:

        X_df = X.copy()

        prediction_arrays = []
        prediction_columns = []
            
        for model_name, values in predictions.items():

            values = np.asarray(values)

            if values.ndim == 1:
                values = values.reshape(-1, 1)
                columns = [str(model_name)]

            elif values.ndim == 2:
                columns = [
                    f"{model_name}_{j + 1}"
                    for j in range(values.shape[1])
                ]

            else:
                raise ValueError(
                    f"Invalid prediction shape for {model_name}: "
                    f"{values.shape}"
                )

            prediction_arrays.append(values)
            prediction_columns.extend(columns)

        Z = np.column_stack(prediction_arrays)
        
        Z_df = pd.DataFrame(
            Z,
            index=X_df.index,
            columns=prediction_columns,
        )
        print(Z_df.head())
        
        if transfer_risk_scenario == None:
            X_aug = pd.concat([X_df, Z_df], axis=1)
        elif transfer_risk_scenario == "target_only":
            X_aug = X_df
        elif transfer_risk_scenario == "compatible":
            # only first and second aux site
            compatible_columns = [col for col in Z_df.columns if col.startswith("site_1") or col.startswith("site_2")]
            X_aug = pd.concat([X_df, Z_df[compatible_columns]], axis=1)
        elif transfer_risk_scenario == "conflicting":
            # only third and fourth aux site
            conflicting_columns = [col for col in Z_df.columns if col.startswith("site_3") or col.startswith("site_4")]
            X_aug = pd.concat([X_df, Z_df[conflicting_columns]], axis=1)
        
        return X_aug

    def train_aux_model(site):

        site_number = int(site.split("_")[-1])

        model = LocalModel(
            X_train=aux_sites[site]["X"],
            y_train=aux_sites[site]["y"],
            random_state=random_state + site_number,
            param_grid=param_grid,
            cv=cv,
            n_jobs=1,
            use_scaler=use_scaler,
        )

        return site, model

    def predict_aux_model(site, model):

        hazard_functions = model.predict_cumulative_hazard_function(X_all)

        predictions = np.asarray(
            [
                [func(t) for t in time_to_predict]
                for func in hazard_functions
            ],
            dtype=float,
        )

        # Preserve 1D output for single-horizon experiments
        if predictions.shape[1] == 1:
            predictions = predictions[:, 0]

        return site, predictions

    sites = list(aux_sites.keys())

    if n_jobs == -1:
        n_site_jobs = min(2, len(sites))
    else:
        n_site_jobs = min(max(1, n_jobs), len(sites))

    trained_models = Parallel(n_jobs=n_site_jobs, backend="loky")(delayed(train_aux_model)(site) for site in sites)

    LocalModels = dict(trained_models)

    n_train = len(target_site["X_train"])
    n_test = len(target_site["X_test"])

    X_all = pd.concat(
        [
            target_site["X_train"],
            target_site["X_test"]
        ],
        axis=0,
        ignore_index=True,
    )

    L = float(np.min(train_times))
    U = float(np.max(train_times))
    
    t_m = U
    t_a =  L + 0.25*(U-L)
    t_b = L + 0.75*(U-L)
    
    if pseudo_feature_sensitivity_analysis is None:
        time_to_predict = np.array([t_m])
    elif pseudo_feature_sensitivity_analysis == 'single_horizon_1':
        time_to_predict = np.array([t_a])
    elif pseudo_feature_sensitivity_analysis == 'single_horizon_2':
        time_to_predict = np.array([t_b])
    elif pseudo_feature_sensitivity_analysis == 'two_horizons':
        time_to_predict = np.array([t_a,t_m])
    else:
        raise ValueError(
            f"Unknown sensitivity_analysis: {pseudo_feature_sensitivity_analysis}"
        )

    prediction_results = Parallel(
        n_jobs=n_site_jobs,
        backend="loky",
    )(
        delayed(predict_aux_model)(
            site,
            model,
        )
        for site, model in LocalModels.items()
    )

    predictions_all = dict(prediction_results)

    TargetAuxPredictionsTrain = {}
    TargetAuxPredictionsTest = {}

    train_end = n_train
    test_end = n_train + n_test

    for site, predictions in predictions_all.items():

        TargetAuxPredictionsTrain[site] = (predictions[:train_end])
        TargetAuxPredictionsTest[site] = (predictions[train_end:test_end])
        
    X_train_aug = X_augment(X=target_site["X_train"], predictions=TargetAuxPredictionsTrain, transfer_risk_scenario=transfer_risk_scenario)
    X_test_aug = X_augment(X=target_site["X_test"], predictions=TargetAuxPredictionsTest, transfer_risk_scenario=transfer_risk_scenario)

    model = LocalModel(
        X_train=X_train_aug,
        y_train=target_site["y_train"],
        param_grid=param_grid,
        cv=cv,
        random_state=random_state,
        use_scaler=use_scaler,
        n_jobs=n_jobs,
    )

    return (model, X_test_aug)

###########################################################################################################################
# FedSurf Model ###########################################################################################################
###########################################################################################################################
def FedSurfModel(
            target_site: Dict[str, pd.DataFrame],
            aux_sites: Dict[str, Dict[str, Any]],
            param_grid = {
                     'randomsurvivalforest__n_estimators': [50, 100,200],
                     'randomsurvivalforest__max_depth': [5,10, None],
                     'randomsurvivalforest__min_samples_split': [2,10],
                     'randomsurvivalforest__min_samples_leaf': [1,5]
                     },
            cv: int = 5,
            random_state: int = 1773,
            n_jobs= -1,
            use_scaler: bool = False):
        
        sites_copy = copy.deepcopy(aux_sites)
        target_copy = copy.deepcopy(target_site)
        target_copy['X'] = target_copy['X_train']
        target_copy['y'] = target_copy['y_train']
        sites_copy['site_0'] = target_copy
        LocalModels = {}

        for site_name, site_data in sites_copy.items():
            site_number = int(
                site_name.split("_")[-1]
                )

            LocalModels[site_name] = LocalModel(
                X_train=site_data["X"],
                y_train=site_data["y"],
                param_grid=param_grid,
                cv=cv,
                random_state=random_state + site_number,
                n_jobs = n_jobs,
                use_scaler=use_scaler,
            )
        site_names = list(LocalModels)
        
        models = [LocalModels[site] for site in site_names]
        sites_X = [sites_copy[site]["X"] for site in site_names]
        sites_y = [sites_copy[site]["y"] for site in site_names]
        num_sites = len(models)

        total_samples = sum(len(X) for X in sites_X)
        prob = [len(X) / total_samples for X in sites_X]     
        act_trees_per_client = np.array([len(model.estimators_) for model in models])
        num_trees = int(np.sum(act_trees_per_client) / num_sites) # average number of trees per client
        rng = np.random.default_rng(seed=random_state) # might cause problems
        # from each site, taken number of trees will be N_k = N_s *(D_k/sum(D_s))
        # where N_s is the total number of trees, D_k is the size of the dataset k
        # and sum(D_s) is the total size of all datasets      

        client_indices = rng.choice([j for j in range(num_sites)], num_trees, p=prob)

        trees_per_client = np.array([np.sum(client_indices == j) for j in range(num_sites)])

        diff = act_trees_per_client - trees_per_client

        while (diff < 0).any():
            neg_idx = rng.choice(np.where(diff < 0)[0])
            pos_idx = rng.choice(np.where(diff > 0)[0])
            trees_per_client[neg_idx] -= 1
            trees_per_client[pos_idx] += 1
            diff = act_trees_per_client - trees_per_client

        fed_trees = []
        tree_scores = []
        
        for model, X,y in zip(models, sites_X, sites_y):
            X_array = X.to_numpy() if isinstance(X, pd.DataFrame) else X
            #X_train,X_val, y_train,y_val  = train_test_split(X,y, test_size=0.3, random_state=random_state, stratify=y['event'])
            #survival_trees = [tree.fit(X_train, y_train) for tree in model.estimators_]
            tree_score = np.array([tree.score(X_array,y) for tree in model.estimators_]) #was X_val, y_val
            sim = np.array(tree_score)
            denominator = np.max(sim) - np.min(sim)
            if denominator == 0:
                sim = np.ones_like(sim) / len(sim) # Uniform probability if all scores are identical
            else:
                sim = (sim - np.min(sim)) / denominator
                sim += 1e-8
                sim /= np.sum(sim)
            tree_scores.append(sim)

        for model, n, p in zip(models, trees_per_client, tree_scores): 

            fed_trees.extend(rng.choice(model.estimators_, n, p=p, replace=False))

        fed_model = RandomSurvivalForest(random_state=random_state)
        fed_model.estimators_ = fed_trees
        return fed_model


# DECIDED TO CUT THIS MODEL
###########################################################################################################################
# FedPRF Model ############################################################################################################
###########################################################################################################################


# def FEDPRFModel(target_site, aux_sites,
#                 time_points = None,
#                 param_grid= {
#                     'n_estimators': [10, 50, 100],
#                     'max_features': ['sqrt', 'log2'],
#                     'max_depth': [None, 10, 20],
#                     'min_samples_split': [2, 5, 10]
#                 },
#                 cv = 5,
#                 random_state= 1773):
    

#     def CreateLocalPartialTable(site):
#         '''
#         Clients first use the observed time Yk and event status δk to form a non-identifying local partial table, 
#         Lk with the following components:
#         Number at risk at t0 ∈ τk, Rk,t0
#         Number of events at t ∈ τk, dk,t
#         Number of censored at t ∈ τk, ck,t.
#         '''

#         site_copy = copy.deepcopy(site)
#         unique_times = np.unique(site_copy['y']['time'])
#         num_unique_times = len(unique_times)
        
#         risks = np.zeros(num_unique_times)
#         risks[0] = np.sum(site_copy['y']['time'] >= unique_times[0]) # Number at risk at t0 ∈ τk, Rk,t0

#         events = np.zeros(num_unique_times)
#         censored = np.zeros(num_unique_times)

#         for i, t in enumerate(unique_times):
#             events[i] = np.sum((site_copy['y']['time'] == t) & (site_copy['y']['event'] == True)) # Number of events at t ∈ τk, dk,t
#             censored[i] = np.sum((site_copy['y']['time'] == t) & (site_copy['y']['event'] == False))   # Number of censored at t ∈ τk, ck,t.

#         Partial_Table = {
#             'unique_times': unique_times,
#             'risks': risks,
#             'events': events,
#             'censored': censored
#         }
#         return Partial_Table
    
#     def CreateSurvivalTables(sites):
#         '''
#         This function creates the global partial table, M, by aggregating the local partial tables Lk from each client k. Then creates Survival Table S by using values in the global partial table M.
#         '''

#         sites_copy = copy.deepcopy(sites)

#         survival_table = {
#             'unique_times': [],
#             'risks': [],
#             'events': [],
#             'censored': [],
#             'survival': []
#             }
        
#         partial_tables = [CreateLocalPartialTable(site) for site in sites_copy.values()]
#         for partial_table in partial_tables:
#             survival_table['unique_times'].extend(partial_table['unique_times'])
            
#         survival_table['unique_times'] = np.sort(np.unique(survival_table['unique_times']))
#         survival_table['risks'] = np.zeros(len(survival_table['unique_times']))
#         survival_table['events'] = np.zeros(len(survival_table['unique_times']))
#         survival_table['censored'] = np.zeros(len(survival_table['unique_times']))

#         for partial_table in partial_tables:
#             indices = np.searchsorted(survival_table['unique_times'], partial_table['unique_times'])
#             survival_table['events'][indices] += partial_table['events']
#             survival_table['censored'][indices] += partial_table['censored']

#         survival_table['risks'][0] = np.sum([partial_table['risks'][0] for partial_table in partial_tables]) # risk at the start

#         # Risk R at timepoint t is calculated as R_t_j = R_(t_j -1) - d_(t_j -1) - c_(t_j -1)

#         for j in range(1, len(survival_table['unique_times'])):
#             survival_table['risks'][j] = (survival_table['risks'][j-1] 
#                                           - survival_table['events'][j-1] 
#                                           - survival_table['censored'][j-1])

#         # calculate global survival function S(t) = PI(1- d_t_j/ R_t_j)
#         survival_table['survival'] = np.zeros(len(survival_table['unique_times']))
#         survival_table['survival'][0] = (1- survival_table['events'][0] / survival_table['risks'][0])

#         for i in range(1, len(survival_table['unique_times'])):
#             if survival_table['risks'][i] != 0:
#                 survival_factor = 1 - survival_table['events'][i] / survival_table['risks'][i]
#                 survival_table['survival'][i] = survival_table['survival'][i-1] * survival_factor
#             else:
#                 survival_table['survival'][i] = survival_table['survival'][i-1]

#         return pd.DataFrame(survival_table)

#     def CreateLeaveOneOutSite(site,i):
        
#         site_copy = copy.deepcopy(site)
#         site_copy['y'] = np.delete(site_copy['y'], i, axis=0)
#         site_copy['X'] = np.delete(site_copy['X'], i, axis=0)
#         return site_copy
    
#     def CreateLeaveOneOutTable(site, site_name, sites):
#         '''
#         After that, the server sends the global partial table, M, along with the global survival function to the clients.
#         Clients compute the leave-out-out global full table followed by the leave-out-out global survival function
#         '''
#         sites_copy = copy.deepcopy(sites)

#         leave_one_out_tables=  {}

#         for item in range(len(site['X'])):
#             sites_loo = copy.deepcopy(sites_copy)
#             site_loo = copy.deepcopy(site)
    
#             loo_site = CreateLeaveOneOutSite(site_loo,item) 
#             sites_loo[site_name] = loo_site
#             leave_one_out_tables[item] = CreateSurvivalTables(sites_loo)
        

#         return leave_one_out_tables

#     def J_k_function(site, site_name, sites, time_points):
#         """
#         J_k(t) = n_global * S(t) - (n_global - 1) * S_loo_i(t)
#         """
#         site_copy = copy.deepcopy(site)
#         sites_copy = copy.deepcopy(sites)

#         Survival_Table = CreateSurvivalTables(sites_copy)

#         if time_points is None:
#             T_k = Survival_Table["unique_times"].to_numpy()
#         else:
#             T_k = np.asarray(time_points)

#         n_site = len(site_copy["X"])
#         n_global = sum(len(s["X"]) for s in sites_copy.values())

#         J_k = np.zeros((n_site, len(T_k)))

#         leave_one_out_tables = CreateLeaveOneOutTable(site_copy, site_name, sites_copy)

#         for n in range(n_site):   # FIX: not range(n_global)
#             S_t_loo = leave_one_out_tables[n]

#             for index, time in enumerate(T_k):
#                 mask = Survival_Table["unique_times"] <= time
#                 S_func_value = Survival_Table.loc[mask, "survival"].iloc[-1] if mask.any() else 1.0

#                 mask_loo = S_t_loo["unique_times"] <= time
#                 S_func_loo = S_t_loo.loc[mask_loo, "survival"].iloc[-1] if mask_loo.any() else 1.0

#                 J_k[n, index] = (
#                     n_global * S_func_value
#                     - (n_global - 1) * S_func_loo
#                 )

#         return J_k
#     def LocalRegressor(site,site_name,sites,time_points=None, param_grid=param_grid, cv=cv, random_state=random_state):

#         Jk = J_k_function(site, site_name, sites, time_points)

#         model = RandomForestRegressor(random_state=random_state)
#         grid_search = GridSearchCV(model, param_grid, cv=cv, n_jobs=1)
        
#         grid_search.fit(site['X'], Jk)
#         return grid_search.best_estimator_

#     #main

#     sites_copy = copy.deepcopy(aux_sites)
#     target_copy = copy.deepcopy(target_site)
#     target_copy['X'] = target_site['X_train']
#     target_copy['y'] = target_site['y_train']
    
#     sites_copy['target'] = target_copy

#     sites_X = [(sites_copy[site]['X']) for site in sites_copy]
#     sites_y = [(sites_copy[site]['y']) for site in sites_copy]
#     site_names = list(sites_copy.keys())
#     LocalRegressors = [
#     LocalRegressor(
#         sites_copy[site],
#         site_name=site,   # use the actual dict key
#         sites=sites_copy,
#         time_points=time_points,
#         random_state=random_state + int(site[-1]) if isinstance(site, str) and site[-1].isdigit() else random_state)
#     for site in sites_copy]
#     models = list(LocalRegressors)
#     num_sites = len(models)

#     total_samples = sum(len(X) for X in sites_X)
#     prob = [len(X) / total_samples for X in sites_X]     
#     act_trees_per_client = np.array([len(model.estimators_) for model in models])
#     num_trees = int(np.sum(act_trees_per_client) / num_sites) # average number of trees per client
#     random.seed(random_state)
#     rng = np.random.default_rng(seed=random_state) # might cause problems

#     N_k = num_trees * np.array(prob) # number of trees per client

#     client_indices = np.random.choice([j for j in range(num_sites)], num_trees, p=prob)
#     trees_per_client = np.array([np.sum(client_indices == j) for j in range(num_sites)]) 
#     diff = act_trees_per_client - trees_per_client
#     while (diff < 0).any():
#         neg_idx = rng.choice(np.where(diff < 0)[0])
#         pos_idx = rng.choice(np.where(diff > 0)[0])
#         trees_per_client[neg_idx] -= 1
#         trees_per_client[pos_idx] += 1
#         diff = act_trees_per_client - trees_per_client

#     J_list = [
#     J_k_function(
#         sites_copy[site],
#         site_name=site,   # not site_names.index(site)
#         sites=sites_copy,
#         time_points=time_points
#     )
#     for site in sites_copy
#     ]

#     tree_scores = []
#     fed_trees = []
#     # Risk hesaplanırken model.predict(X) yapıldıktan sonra bunun son sütununu alınacak (clipped)
#     # ardından concordance_index_censored bu risk score kullanılarak hesaplanacak.
#     #for model, y_train in zip(models, sites_y): # fix this for for rsf, (_, yc_t), (Xc_v, yc_v) in zip(client_models, client_data, val_client_data): DONE
#     for model, X, J in zip(models, sites_X, J_list):
#         X_train, X_val = train_test_split(X, test_size=0.2, random_state=random_state)
#         J_train, J_val = train_test_split(J, test_size=0.2, random_state=random_state)
#         tree_score = np.array([tree.score(X_val, J_val) for tree in model.estimators_])
#         #tree_score = [tree_pred.score() for tree_pred in tree_preds] # Burada burası yerine score(X,y) kullanarak daha düzgün sonuçlar alabiliriz DONE
#         sim = np.array(tree_score)
#         denominator = np.max(sim) - np.min(sim)
#         if denominator == 0:
#             sim = np.ones_like(sim) / len(sim)
#         else:

#             sim = (sim - np.min(sim)) / denominator
#             sim += 1e-8
#             sim /= np.sum(sim)
            

#         tree_scores.append(sim)

#     for model, n, prob in zip(models, trees_per_client, tree_scores):
#         n = int(n)
#         if n <= 0:
#             continue

#         top_indices = np.argsort(prob)[-n:][::-1]
#         fed_trees.extend([model.estimators_[i] for i in top_indices])

#     fed_model = RandomForestRegressor(
#     random_state=random_state,
#     n_estimators=len(fed_trees)
# )

#     fed_model.estimators_ = fed_trees
#     fed_model.n_estimators = len(fed_trees)
#     fed_model.n_features_in_ = fed_trees[0].n_features_in_
#     fed_model.n_outputs_ = fed_trees[0].n_outputs_

#     return fed_model, J_k_function(target_copy, site_name='target', sites=sites_copy, time_points=time_points)