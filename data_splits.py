import functools
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def legal_split(split_fn):
    """
    Wraps a splitting function. It ensures that
    * (pre-split) the number of clients is greater than zero;
    * (pre-split) the number of clients is smaller than the number of samples;
    * (pre-split) the original X and y have the same length;
    * (post-split) the X and y for each client have the same length;
    * (post-split) each y contains at least one non-censored sample;
    * (post-split) each dataset contains at lest 'min_samples' samples;
    * (post-split) each sample has been assigned to one client dataset.

    :param split_fn: split function to be wrapped
    :return: wrapped split function
    """
    @functools.wraps(split_fn)
    def legal_split_fn(
            num_sites: int,
            X: np.ndarray,
            y: np.ndarray,
            min_samples: int = 2,
            random_state: int = 1773,
            **kwargs
    ):

        # preliminary checks
        assert num_sites > 0, f"The number of clients must be greater than zero. Found {num_sites} instead."
        assert num_sites <= len(X), f"The number of clients must be <= the number of samples. " \
                                      f"Found {num_sites}, {len(X)} instead."
        assert len(X) == len(y), f"X and y must have the same length. Found {len(X)} and {len(y)} instead."

        np.random.seed(random_state)
        original_size = len(X)
        site_size = 0

        # perform split
        sites = split_fn(num_sites, X, y, min_samples=min_samples, random_state = random_state, **kwargs)

        # post-split checks

        for site in sites:
            assert len(sites[site]['X']) == len(sites[site]['y']), f"Found a different number of inputs and outputs ({len(sites[site]['X'])}, {len(sites[site]['y'])})."
            assert sum(sites[site]['y']["event"]) > 0, "Each client dataset must contain at least one event."
            assert len(sites[site]['X']) >= min_samples, f"Each client dataset must have at least {min_samples} samples."
            site_size += len(sites[site]['X'])
        '''
        assert len(target_data['X_train']) == len(target_data['y_train']), f"Found a different number of inputs and outputs ({len(target_data['X_train'])}, {len(target_data['y_train'])})."
        assert sum(target_data['y_train']["event"]) > 0, "Each client dataset must contain at least one event."
        assert len(target_data['X_train']) >= min_samples, f"Each client dataset must have at least {min_samples} samples."
        
        assert len(target_data['X_test']) == len(target_data['y_test']), f"Found a different number of inputs and outputs ({len(target_data['X_test'])}, {len(target_data['y_test'])})."
        assert sum(target_data['y_test']["event"]) > 0, "Each client dataset must contain at least one event."
        assert len(target_data['X_test']) >= min_samples, f"Each client dataset must have at least {min_samples} samples."
        
        site_size += len(target_data['X_train']) + len(target_data['X_test'])
        '''
        assert original_size == site_size, f"The original number of samples ({original_size}) differs from the " \
                                             f"client samples ({site_size})."
        return sites

    return legal_split_fn



def _extract_min_samples(
        num_sites: int,
        X: np.ndarray,
        y: np.ndarray,
        min_samples: int,
        random_state: int = 1773
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """
    Assigns 'min_samples' samples to each client dataset with stratified sampling on the event indicator. Each client
    dataset must contain at least two samples.

    :param num_sites: the number of clients in the federation
    :param X: the original input dataset with shape (n, d)
    :param y: the original output dataset with shape (n,)
    :param min_samples: the minimum number of samples each client must receive
    :return: a tuple containing (i) X without the samples assigned to the clients (ii) y without the samples assigned to
    the clients (iii) a list of tuples containing the client datasets with the minimum number of samples assigned
    """
    assert min_samples >= 2, f"Each dataset should contain at least two samples. Found {min_samples} instead."
    assert len(X) >= num_sites * min_samples, f"Not enough data for the clients."
    site_data = []
    for j in range(num_sites):
        X, Xj, y, yj = train_test_split(X, y, stratify=y["event"],  random_state= random_state, test_size=min_samples)
        site_data.append((Xj, yj))
        assert len(Xj) >= min_samples, f"Each client dataset must contain at least {min_samples} samples."
    return X, y, site_data


@legal_split
def label_skewed_split(
        num_sites: int,
        X: np.ndarray,
        y: np.ndarray,
        min_samples: int = 2,
        alpha: float = 1.0,
        num_bins: int = 10,
        test_size: float = 0.3,
        random_state = 1773
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Applies label-skewed splitting [1] to the original (X, y) survival dataset to obtain a list of federated datasets.

    References:
    [1] Archetti, A., Lomurno, E., Lattari, F., Martin, A., & Matteucci, M. (2023). Heterogeneous Datasets for Federated
        Survival Analysis Simulation. https://arxiv.org/abs/2301.12166

    :param num_sites: the number of clients in the federation
    :param X: the original input dataset with shape (n, d)
    :param y: the original output dataset with shape (n,)
    :param min_samples: the minimum number of samples each client must receive
    :param alpha: distribution similarity parameter alpha > 0
    :param num_bins: the number of discretization bins to which the times are assigned
    :return: a list of datasets containing the original samples assigned to the federation clients with label-skewed
    splitting
    """

    assert alpha > 0.0, f"Alpha must be greater than 0. Found {alpha} instead."
    assert num_bins > 0, f"The number of bins must be greater than 0. Found {num_bins} instead."

    np.random.seed(random_state)
    # extract a minimum number of samples for each client
    X, y, site_data = _extract_min_samples(
        num_sites,
        X,
        y,
        min_samples,
        random_state=random_state,
    )

    bins = np.linspace(y["time"].min(), y["time"].max(), num_bins + 1)
    y_classes = np.digitize(y["time"], bins[1:], right=True)
    classes = np.sort(np.unique(y_classes))
    num_samples_per_class = [len(np.where(y_classes == classes[c])[0]) for c in range(len(classes))]

    # Dirichlet distribution evaluation
    d = np.random.dirichlet(np.ones(num_sites) * alpha, len(classes))
    for c in range(len(classes)):
        d[c] = np.round(d[c] / d[c].sum() * num_samples_per_class[c])

        # rounding error correction
        conv_error = d[c].sum() - num_samples_per_class[c]
        while conv_error > 0:
            rnd_client = np.random.choice(np.where(d[c] > 0)[0])
            d[c, rnd_client] -= 1
            conv_error -= 1
        while conv_error < 0:
            rnd_client = np.random.randint(num_sites)
            d[c, rnd_client] += 1
            conv_error += 1

        # check if correction worked
        assert d[c].sum() == num_samples_per_class[c], f"{d[c].sum()} != {num_samples_per_class[c]}"
        d = d.astype(int)
    # Build client datasets using disjoint subsets of each bin.
    class_idx = [
        np.where(y_classes == classes[c])[0]
        for c in range(len(classes))
    ]

    # Shuffle each bin once.
    for indices in class_idx:
        np.random.shuffle(indices)

    for j in range(num_sites):
        idx = []

        for c in range(len(classes)):
            count = int(d[c, j])

            # Assign the next records from this bin.
            idx.extend(class_idx[c][:count].tolist())

            # Remove them from the pool available to subsequent sites.
            class_idx[c] = class_idx[c][count:]

        Xj, yj = site_data[j]

        Xj = np.concatenate([Xj, X[idx]])
        yj = np.concatenate([yj, y[idx]])

        Xj = pd.DataFrame(
            Xj,
            columns=[f"X_{i}" for i in range(Xj.shape[1])]
        )

        site_data[j] = (Xj, yj)

    # All remaining records must have been consumed.
    assert all(len(indices) == 0 for indices in class_idx), (
        "Some records were not assigned to a site."
    )
    '''
    target_site = {'X_train': None, 'X_test': None,
                     'y_train': None, 'y_test': None}
    
    target_site['X_train'], target_site['X_test'], target_site['y_train'], target_site['y_test'] = \
    train_test_split(site_data[0][0], site_data[0][1], test_size=test_size, random_state=random_state, stratify=site_data[0][1]['event'])
    '''
    site_data = sorted(site_data, key=lambda x: len(x[0]))
    for j in range(num_sites):
            print(f"Site {j} has {len(site_data[j][0])} samples.")

    sites = {}
    for i in range(0, num_sites):
        sites[f'site_{i}'] = {}
        sites[f'site_{i}']['X'], sites[f'site_{i}']['y']=site_data[i][0], site_data[i][1]

    return sites
