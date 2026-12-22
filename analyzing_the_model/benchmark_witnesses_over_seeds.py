import glob, re, sys, os, itertools
from functools import partial
import h5py
import scipy.special
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# Witness scores. One score per state (minimum over modes); a state is predicted
# nonclassical if score < threshold (threshold = -tolerance in the notebook).
# images: (num_states, modes, shots)
# --------------------------------------------------------------------------
def MandelQ_scores(images):
    n = images.astype(float)
    m1, m2 = n.mean(-1), (n**2).mean(-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        Q = (m2 - m1**2)/m1 - 1
    Q = np.where(m1 == 0, 0., Q)               # vacuum: classical
    return Q.min(axis=1)

def Order3_scores(images):
    n = images.astype(float)
    m1, m2, m3 = n.mean(-1), (n**2).mean(-1), (n**3).mean(-1)
    return (m1*m3 - m1*m2 + m1**2 - m2**2).min(axis=1)

def _klyshko_mode(n):
    nmax = int(n.max())
    p = np.histogram(n, bins=np.arange(nmax + 2), density=True)[0]
    if nmax == 0: return 1.0
    if nmax == 1: return np.sqrt(p[0]*(2 - p[0])) - p[0] - p[1]
    if nmax == 2: return 2*p[0]*p[2] - p[1]**2
    return min((k + 2)*p[k]*p[k + 2] - (k + 1)*p[k + 1]**2 for k in range(nmax - 2))

def Klyshko_scores(images):
    return np.array([min(_klyshko_mode(m) for m in state) for state in images])

# --- click-statistics witnesses (N_detectors = number of bins of the multiplexed detector) ---
def Binomial_scores(images, N_detectors):
    c = images.astype(float)
    m = c.mean(-1)
    return (c.var(-1) - m + m**2/N_detectors).min(axis=1)

def Order3Click_scores(images, N_detectors):
    c = images.astype(float)
    m1, m2, m3 = c.mean(-1), (c**2).mean(-1), (c**3).mean(-1)
    tmp1 = (m3 - 3*m2 + 2*m1)*m1
    tmp2 = m2**2 - 2*m2*m1 + m1**2
    return (tmp1 - (N_detectors - 2)/(N_detectors - 1)*tmp2).min(axis=1)

# --- witnesses based on the smallest eigenvalue of a matrix of probabilities ---
def _min_eig(M):
    return np.linalg.eigvalsh(M).min()          # M is symmetric -> real eigenvalues

def _int_matrix(rho, cutoff, N_detectors=None):
    """ integer indexing; N_detectors=None: M_jk = binom(j+k,j) p_{j+k}, otherwise M_jk = c_{j+k}/binom(N,j+k) """
    if cutoff < 3: return None
    d = int((cutoff + 1)/2)
    if N_detectors is None:
        return np.array([[scipy.special.binom(j + k, j)*rho[j + k] for k in range(d)] for j in range(d)])
    return np.array([[rho[j + k]/scipy.special.binom(N_detectors, j + k) for k in range(d)] for j in range(d)])

def _half_int_matrix(rho, cutoff, N_detectors=None):
    if cutoff < 4: return None
    d = int(cutoff/2)
    h = np.arange(d) + 0.5                       # half-integer indices 0.5, 1.5, ...
    if N_detectors is None:
        return np.array([[scipy.special.binom(j + k, j)*rho[int(j + k)] for k in h] for j in h])
    return np.array([[rho[int(j + k)]/scipy.special.binom(N_detectors, j + k) for k in h] for j in h])

def _min_eig_of_rho(rho, cutoff, N_detectors=None):
    """ min of the smallest eigenvalue of the integer- and half-integer-indexed matrix (1.0 if the matrix does not exist) """
    vals = [1.0]
    for build in (_int_matrix, _half_int_matrix):
        M = build(rho, cutoff, N_detectors)
        if M is not None: vals.append(_min_eig(M))
    return min(vals[1:]) if len(vals) > 1 else 1.0

def _mode_probabilities(n):
    nmax = int(n.max())
    return np.histogram(n, bins=np.arange(nmax + 2), density=True)[0], nmax

def Gen_Klyshko_scores_1_mode(images):
    """ single mode """
    if images.shape[1] != 1: raise Exception('This code was written for a single mode!')
    return np.array([_min_eig_of_rho(*_mode_probabilities(x[0])) for x in images])

def GeneralizedKlyshkoClick_scores(images, N_detectors):
    """ minimum over modes of the smallest eigenvalue (the notebook counts every mode as a separate prediction) """
    return np.array([min(_min_eig_of_rho(*_mode_probabilities(m), N_detectors=N_detectors) for m in x) for x in images])

def _joint_probabilities(x, levels):
    """ x: (modes, shots). p[n_1,...,n_M] for n_m = 0..levels-1, normalised with ALL shots.
        Shots with n_m >= levels in some mode (overflow bin) are left out. """
    n = x.T
    inside = (n < levels).all(axis=1)
    p = np.zeros((levels,)*x.shape[0])
    np.add.at(p, tuple(n[inside].T), 1.0)
    return p/n.shape[0]

def Gen_Klyshko_scores_6_modes(images, levels=4, include_half_int=True):
    """ Multi-index generalized Klyshko witness; photon numbers 0..levels-1 are resolved, 'levels+' is discarded. """
    modes = images.shape[1]
    a, b = (levels - 1)//2, levels//2
    index_sets = {'int': np.arange(a + 1), 'half': np.arange(b) + 0.5}
    patterns = itertools.product(index_sets if include_half_int else ['int'], repeat=modes)
    blocks = []                                   # state-independent: index sets and binomial prefactors
    for s in patterns:
        J = np.array(list(itertools.product(*[index_sets[t] for t in s])))     # (d, modes)
        S = J[:, None, :] + J[None, :, :]                                       # j+k, (d, d, modes)
        coeff = scipy.special.binom(S, J[:, None, :]).prod(-1)                   # prod_m binom(j_m+k_m, j_m)
        blocks.append((coeff, tuple(np.rint(S).astype(int).transpose(2, 0, 1))))
    out = []
    for x in images:
        p = _joint_probabilities(x, levels)
        out.append(min(np.linalg.eigvalsh(coeff*p[idx]).min() for coeff, idx in blocks))
    return np.array(out)

def Second_order_6_mode_scores(images):
    """ smallest eigenvalue of the (modes+1)x(modes+1) matrix of moments <:n_j n_k:> (mode order as in the notebook) """
    out = []
    for x in images:
        modes = x.shape[0]
        n = x.astype(float)[::-1]                # notebook indexes the modes from the back
        M = np.zeros((modes + 1, modes + 1))
        M[0, 0] = 1.
        M[0, 1:] = M[1:, 0] = n.mean(-1)
        M[1:, 1:] = n @ n.T/n.shape[-1] - np.diag(n.mean(-1))   # <:n_j n_k:>: the diagonal is <n_l^2> - <n_l>
        out.append(_min_eig(M))
    return np.array(out)

WITNESSES = {'Mandel Q': MandelQ_scores, '3rd-order witness': Order3_scores, 'Klyshko': Klyshko_scores}

def click_witnesses(N_detectors):
    return {'Binomial parameter': partial(Binomial_scores, N_detectors=N_detectors),
            '3rd-order click witness': partial(Order3Click_scores, N_detectors=N_detectors),
            'Generalized Klyshko (click)': partial(GeneralizedKlyshkoClick_scores, N_detectors=N_detectors)}

# --------------------------------------------------------------------------
def load_splits(dataset, shots=1000, no_scheduler=False, split='auto'):
    """ split = 'test', 'train' or 'auto' (test_ds if the file has one, train_ds otherwise).
        Returns {seed: (images, labels)}. Files without a seed (old naming) are returned as seed 0. """
    suffix = '_no_scheduler' if no_scheduler else ''
    files = {}
    for f in sorted(glob.glob(f'saved_params/{dataset}/train_test_{dataset}_M{shots}_SEED*{suffix}.hdf5')):
        m = re.search(r'_SEED(\d+)(_no_scheduler)?\.hdf5$', f)
        if (m.group(2) is not None) != no_scheduler: continue   # do not mix both file kinds
        files[int(m.group(1))] = f
    old = f'saved_params/{dataset}/train_test_{dataset}_M{shots}.hdf5'
    if not files and os.path.isfile(old): files = {0: old}
    if not files: raise Exception(f'no train_test files found for {dataset}, M={shots}')
    out = {}
    for seed, f in files.items():
        with h5py.File(f, 'r') as fp:
            group = ('test_ds' if 'val_ds' in fp else 'train_ds') if split == 'auto' else f'{split}_ds'
            out[seed] = (np.array(fp[f'{group}/images']), np.array(fp[f'{group}/labels']))
            print(f'seed {seed}: using {group} ({len(out[seed][1])} states)')
    return out

def accuracy_curve(scores, labels, thresholds):
    """ classical / nonclassical accuracy for every threshold (predict nonclassical if score < thr) """
    pred = scores[:, None] < thresholds[None, :]
    cl  = 1 - pred[labels == 0].mean(0)
    ncl = pred[labels == 1].mean(0)
    return cl, ncl

def Witness_performance_over_seeds(dataset, shots=1000, no_scheduler=False, num_thresholds=400,
                                   split='auto', witnesses=None):
    witnesses = WITNESSES if witnesses is None else witnesses
    splits = load_splits(dataset, shots, no_scheduler, split)
    print('seeds:', list(splits))
    results = {}
    for name, fn in witnesses.items():
        scores = {s: fn(x) for s, (x, y) in splits.items()}
        pooled = np.concatenate(list(scores.values()))
        pooled = pooled[np.isfinite(pooled)]
        # one common threshold grid for all seeds -> curves can be averaged point by point
        thr = np.unique(np.concatenate([[pooled.min() - 1e-9], np.quantile(pooled, np.linspace(0, 1, num_thresholds)),
                                        [pooled.max() + 1e-9]]))
        curves = np.array([accuracy_curve(scores[s], splits[s][1], thr) for s in splits])  # (seeds, 2, thr)
        results[name] = pd.DataFrame({'threshold': thr,
            'cl_mean': curves[:, 0].mean(0),  'cl_std': curves[:, 0].std(0, ddof=1) if len(splits) > 1 else 0.,
            'ncl_mean': curves[:, 1].mean(0), 'ncl_std': curves[:, 1].std(0, ddof=1) if len(splits) > 1 else 0.})
    return results