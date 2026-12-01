import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.model_selection import train_test_split
from scipy.optimize import brentq

def get_predictor(X, beta, b11, b12, ph_type = 'linear'):

    if ph_type == 'linear' or ph_type == 'non-ph':
        return X @ beta
    elif ph_type == 'nonlinear':   
        return X @ beta + b11 *(X[:,0]**2-1) + b12 * X[:,1]*X[:,2] 


def data_generation(
    n= 100, # Number of samples to generate. Target will have n + 50 samples
    p= 10, # Number of features. Constant.
    censoring_rate= 0.5, # Censoring rate between 0 and 1
    beta = None, # will be constant for all sites. Aux sites will have beta + noise
    sigma_square = None, # can be 0.1 or 1
    test_size= None, # test size will be constant for target int 1000 and None for aux sites
    ph_type = 'linear', # proportional hazard type that will be used in get_predictor function. It can be 'linear', 'nonlinear', or 'non-ph'
    transfer_risk_scenario = False, # if True, Assessment of Negative-Transfer Risk section of the paper will be implemented.
    random_state: int = 1773,
    site: int = 0
) -> pd.DataFrame:

    # Generate X
    X = np.zeros((n, p))
    p_cont = p//2
    X[:,:p_cont] = stats.multivariate_normal.rvs(
        mean = np.zeros(p_cont), 
        cov = np.eye(p_cont), 
        size = n, 
        random_state=random_state
        )
    
    for i in range(X[:,p_cont:].shape[1]):
        X[:,-i-1] = stats.bernoulli.rvs(
            p= 0.4, 
            size =  n, 
            random_state=random_state
            )
    
    # Survival time generation

    b11_k = 0.5
    b12_k = 0.5
    if transfer_risk_scenario:
        print("Negative-Transfer Risk Sensitivity Analysis is implemented. Sites will have different beta without noise")
        if site != 0: # for aux sites
            if site == 1 or site == 2:
                beta = beta
            elif site == 3 or site == 4:
                beta = -np.asarray(beta)
    else:
        print("Negative-Transfer Risk Sensitivity Analysis is not implemented. All sites will have the same beta with noise.")
        if site != 0: # for aux sites
            b11_k = stats.norm.rvs(loc=0.5, scale=np.sqrt(sigma_square), size=1, random_state=site)
            b12_k = stats.norm.rvs(loc=0.5, scale=np.sqrt(sigma_square), size=1, random_state=site+100)
            beta = beta + stats.norm.rvs(scale = np.sqrt(sigma_square), size = p, random_state=site) # each site will have different beta, but they are same for each repeat
    
    predictor = get_predictor(
        X= X,
        beta= beta,
        b11= b11_k,
        b12= b12_k,
        ph_type= ph_type)
    
    
    
    # shape
    loc_shape = 2
    scale_shape = 0.2
    myclip_L_shape = 0.5
    myclip_U_shape = 5
    L_shape, U_shape = (myclip_L_shape - loc_shape) / scale_shape, (myclip_U_shape - loc_shape) / scale_shape
    if transfer_risk_scenario:
        shape_parameter = loc_shape
    else:
        shape_parameter = stats.truncnorm.rvs(a = L_shape, b = U_shape, loc = loc_shape,scale = scale_shape, random_state = site)

    # median survival time
    loc_median = 24
    scale_median = 6
    myclip_L_median = 6
    myclip_U_median = 60
    L_median, U_median = (myclip_L_median - loc_median) / scale_median, (myclip_U_median - loc_median) / scale_median
    if transfer_risk_scenario:
        baseline_median = loc_median
    else:
        baseline_median = stats.truncnorm.rvs(a = L_median, b = U_median, loc = loc_median, scale = scale_median, random_state = site)
        
    U_ik = stats.uniform.rvs(size = n, random_state=site)
    if ph_type == 'linear' or ph_type == 'nonlinear':
        q = shape_parameter
    elif ph_type == 'non-ph':
        q = b11_k*(1.5**(X[:,5]))
        
    T = baseline_median*(-np.log(U_ik)/(np.log(2)*np.exp(predictor)))**(1/q) # personalized survival time. This is the same for all ph_types. Because we have already included the ph_type in the conditional_cumulative_hazard function.

    # Censoring 
    def calibrate_censoring_rate(
        T_censoring: np.ndarray,
        censoring_rate: float,
    ) -> float:
        
        t = np.asarray(T_censoring, dtype=float)
        r = float(censoring_rate)

        if not np.isfinite(r) or not 0 <= r < 1:
            raise ValueError("censoring_rate must be in [0, 1).")

        if t.ndim != 1 or t.size == 0:
            raise ValueError("T_censoring must be a nonempty 1-D array.")

        if not np.all(np.isfinite(t)) or np.any(t <= 0):
            raise ValueError(
                "T_censoring must contain finite, strictly positive event times."
            )

        if r == 0:
            return 0.0

        # Work in rescaled time units for numerical convenience.
        time_unit = float(np.median(t))
        t_scaled = t / time_unit

        def objective(rate_scaled: float) -> float:
            # -expm1(-x) evaluates 1 - exp(-x).
            expected_censoring = np.mean(
                -np.expm1(-rate_scaled * t_scaled)
            )
            return float(expected_censoring - r)

        upper = 1.0
        while objective(upper) < 0:
            upper *= 2.0

            if not np.isfinite(upper):
                raise RuntimeError(
                    "Could not bracket the censoring-rate parameter."
                )

        rate_scaled = brentq(
            objective,
            0.0,
            upper,
            xtol=1e-12,
        )

        return float(rate_scaled / time_unit)

    
    lambda_c = calibrate_censoring_rate(
        T_censoring=T,
        censoring_rate=censoring_rate
        )
    if not np.isfinite(lambda_c) or lambda_c <=  0:
        C = np.full(T.shape, np.inf)
    else:
        C = np.random.default_rng(site).exponential(
            scale=1.0 / lambda_c,
            size=T.shape,
        )
    observed_time = np.minimum(T, C)
    event_indicator = T <= C
    
    # Constructing DataFrame
    col_names = [f'X_{i}' for i in range(p)]
    df = pd.DataFrame(X, columns=col_names)
    df['time'] = observed_time
    df['event'] = event_indicator

    X = df.drop(columns=['time', 'event']) 
    y = np.array(
        [(event, time) for event, time in zip(df['event'], df['time'])],
        dtype=[('event', 'bool'), ('time', 'float64')]
    )
    
    if test_size==None:
        return X,y
    
    else:
        # Train-Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size, 
            random_state=random_state, 
            stratify=y['event']
        )

        return X_train, X_test, y_train, y_test
    
    
def federated_data_generation(
        n= [100,100,100,100,100], # Number of samples to generate for each site.
        p= [10,10,10,10,10], # Number of features for each site. will be constant
        censoring_rate= [0.3,0.3,0.3,0.3,0.3], # a better default value ill be decided 
        beta = [0.5,-0.5,0.3,0.3,0.5,1.7,-0.3,0.4,1.4,-0.2], # beta target
        sigma_square = 0.1, # can be 0.1, 0.25, or 1
        test_size= 1000, # test size will be constant int 1000,
        ph_type = 'linear', # proportional hazard type that will be used in get_predictor function. It can be 'linear', 'nonlinear', or 'non-ph'
        transfer_risk_scenario = False, # if True, Assessment of Negative-Transfer Risk section of the paper will be implemented.
        random_state: int = 1773,
):
    
    target = {'X_train': None, 'X_test': None, 'y_train': None, 'y_test': None}
    aux = {
    'site_1': {},
    'site_2': {},
    'site_3': {},
    'site_4': {}
    }
    target['X_train'], target['X_test'], target['y_train'], target['y_test'] = data_generation(
        n = n[0] + test_size, # target will have n + test_size samples
        p = p[0],
        censoring_rate = censoring_rate[0],
        beta=beta,
        test_size=test_size,
        ph_type=ph_type,
        transfer_risk_scenario = transfer_risk_scenario,
        random_state=random_state,
        site = 0
        )
    
    for i in range(1, len(n)):
        aux[f'site_{i}']['X'], aux[f'site_{i}']['y'] = data_generation(
            n = n[i],
            p = p[i],
            censoring_rate = censoring_rate[i],
            beta=beta,
            sigma_square = sigma_square,
            test_size=None,
            ph_type=ph_type,
            transfer_risk_scenario = transfer_risk_scenario,
            random_state=random_state + i*100,
            site = i
            )
        
    return target, aux