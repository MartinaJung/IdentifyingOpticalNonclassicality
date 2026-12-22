import glob, os, sys
import h5py
import numpy as np
import pandas as pd
import jax.numpy as jnp
from flax.traverse_util import unflatten_dict
from model_DenseFF import DenseFF

def Load_DenseFF_results(file:str) -> tuple:
    """ Reads a Results_*.hdf5 file written by save_predictions in main_DenseFF.py.
        returns the flax parameters {'params': {'Dense_i': {'kernel':..., 'bias':...}}}, the best epoch and the attributes
    """
    flat = {}
    with h5py.File(file, 'r') as f:
        f.visititems(lambda name, obj: flat.update({tuple(name.split('/')): jnp.array(obj[()])})
                     if isinstance(obj, h5py.Dataset) and name.startswith('params/') else None)
        best_epoch = int(f['best_epoch'][()])
        attrs = dict(f.attrs)
    return unflatten_dict(flat), best_epoch, attrs

def Load_split(dataset:str, shots:int, seed:int, no_scheduler:bool, split:str='test') -> dict:
    """ Loads the 'train', 'val' or 'test' set saved by save_train_test_ds_as_hdf5 in main_DenseFF.py """
    suffix = '_no_scheduler' if no_scheduler else ''
    file = f'saved_params/{dataset}/hist_train_test_{dataset}_M{shots}_SEED{seed}{suffix}.hdf5'
    with h5py.File(file, 'r') as f:
        return {'hist': np.array(f[f'{split}_ds/images']), 'labels': np.array(f[f'{split}_ds/labels']).reshape(-1)}

def Collect_performance_DenseFF(dataset:str, el:int=1, kshots:int=1, regularization:float=0.0,
                                split:str='test', no_scheduler:bool=True) -> pd.DataFrame:
    """ Evaluates the saved DenseFF parameters of every seed in
            saved_params/{dataset}/{el}el/{kshots}kshots/DenseFF/Seed*_for_traintest/
        for exactly one regularization strength on the given split (default: test set of that seed).
        Unlike the accuracies stored in the hdf5 files (computed on the training set), the performance is recomputed.
        returns one row per seed
    """
    pattern = f'saved_params/{dataset}/{el}el/{kshots}kshots/DenseFF/Seed*_for_traintest/Results_*.hdf5'
    files = [f for f in sorted(glob.glob(pattern)) if ('_no_scheduler' in os.path.basename(f)) == no_scheduler]
    rows = []
    for file in files:
        params, best_epoch, attrs = Load_DenseFF_results(file)
        if float(attrs['REGULARIZATION']) != float(regularization): # exact comparison
            continue
        layers = sorted(params['params'], key=lambda name: int(name.split('_')[1]))
        model = DenseFF(features=tuple(int(params['params'][l]['kernel'].shape[1]) for l in layers))
        seed = int(attrs['SEED'])
        ds = Load_split(dataset, int(attrs['SHOTS']), seed, no_scheduler, split)
        pred = np.asarray(model.apply(params, jnp.array(ds['hist']))).reshape(-1)
        labels = ds['labels']
        rows.append({'seed': seed, 'regularization': float(attrs['REGULARIZATION']), 'best_epoch': best_epoch,
                     f'classical_accuracy_{split}': np.mean(pred[labels == 0] < 0.5),
                     f'nonclassical_accuracy_{split}': np.mean(pred[labels == 1] > 0.5),
                     f'{split}_accuracy': np.mean((pred > 0.5) == labels)})
    if len(rows) == 0:
        raise Exception(f'Could not find any file with regularization {regularization} for {pattern}')
    df = pd.DataFrame(rows).sort_values('seed').reset_index(drop=True)
    if df['seed'].duplicated().any():
        raise Exception(f'More than one file for one seed: {df["seed"][df["seed"].duplicated()].tolist()}')
    return df

def Average_over_seeds(df:pd.DataFrame, split:str='test') -> pd.DataFrame:
    """ mean and std (over the seeds) of the accuracies """
    cols = [f'classical_accuracy_{split}', f'nonclassical_accuracy_{split}', f'{split}_accuracy']
    return pd.DataFrame({'mean': df[cols].mean(), 'std': df[cols].std().fillna(0.)}) # std of a single seed is NaN

def Collect_performance_AlCla(dataset:str, el:int=2, kshots:int=1, regularization:float=0.0,
                              split:str='test') -> pd.DataFrame:
    """ Reads the Predictions_{split}_*.csv files (Extract_prediction_with_validation_ds in prediction_collection.py) in
            saved_params/{dataset}/{el}el/{kshots}kshots/Seed*_for_traintest/
        and keeps the row with exactly this regularization. returns one row per seed
    """
    pattern = f'saved_params/{dataset}/{el}el/{kshots}kshots/Seed*_for_traintest/Predictions_{split}_*.csv'
    rows = []
    for file in sorted(glob.glob(pattern)):
        seed = int(file.split('/Seed')[-1].split('_for_traintest')[0])
        df = pd.read_csv(file, header=0)
        df = df[df['regularization'] == float(regularization)] # exact comparison
        if len(df) == 0:
            continue
        if len(df) > 1:
            raise Exception(f'More than one row with regularization {regularization} in {file}')
        rows.append({'seed': seed, 'regularization': float(regularization),
                     f'classical_accuracy_{split}': float(df[f'classical_accuracy_{split}'].iloc[0]),
                     f'nonclassical_accuracy_{split}': float(df[f'nonclassical_accuracy_{split}'].iloc[0])})
    if len(rows) == 0:
        raise Exception(f'Could not find any file with regularization {regularization} for {pattern}')
    df = pd.DataFrame(rows).sort_values('seed').reset_index(drop=True)
    if df['seed'].duplicated().any():
        raise Exception(f'More than one file for one seed: {df["seed"][df["seed"].duplicated()].tolist()}')
    return df

def Compare_DenseFF_vs_AlCla(dataset:str='ds12_fixed', kshots:int=1, regularization:float=0.0, split:str='test',
                             el_DenseFF:int=1, el_AlCla:int=2, no_scheduler:bool=True,
                             common_seeds_only:bool=True) -> pd.DataFrame:
    """ classical and nonclassical accuracy (mean and std over the seeds) of the DenseFF and the AlCla model.
        common_seeds_only: only seeds for which both models exist, i.e. identical test sets
    """
    models = {'DenseFF': Collect_performance_DenseFF(dataset, el_DenseFF, kshots, regularization, split, no_scheduler),
              f'AlCla {el_AlCla}el': Collect_performance_AlCla(dataset, el_AlCla, kshots, regularization, split)}
    if common_seeds_only:
        common = set.intersection(*(set(df['seed']) for df in models.values()))
        if len(common) == 0:
            raise Exception(f'The models have no seed in common: { {k: v["seed"].tolist() for k, v in models.items()} }')
        for name, df in models.items():
            dropped = sorted(set(df['seed']) - common)
            if dropped:
                print(f'{name}: ignoring seeds {dropped} (not available for both models)')
        models = {name: df[df['seed'].isin(common)] for name, df in models.items()}
    cl, ncl = f'classical_accuracy_{split}', f'nonclassical_accuracy_{split}'
    return pd.DataFrame([{'model': name, 'num_seeds': len(df),
                          'cl_mean': df[cl].mean(), 'cl_std': df[cl].std() if len(df) > 1 else 0.,
                          'ncl_mean': df[ncl].mean(), 'ncl_std': df[ncl].std() if len(df) > 1 else 0.}
                         for name, df in models.items()])

if __name__ == "__main__":
    dataset = sys.argv[1] if len(sys.argv) > 1 else 'ds12_fixed'
    kshots = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    table = Compare_DenseFF_vs_AlCla(dataset, kshots, regularization=0.0)
    for _, r in table.iterrows():
        print(f'{r["model"]:12s} ({r["num_seeds"]} seeds)  '
              f'classical: {r["cl_mean"]:.4f} +- {r["cl_std"]:.4f}   nonclassical: {r["ncl_mean"]:.4f} +- {r["ncl_std"]:.4f}')
