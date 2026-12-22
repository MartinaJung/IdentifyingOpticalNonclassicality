import glob, os, shutil, sys
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from analyzing_the_model import benchmark_witnesses_over_seeds as bm

plt.rcParams['text.usetex'] = shutil.which('latex') is not None # LaTeX only if it is installed
plt.rcParams['font.size'] = 22
plt.rcParams['font.family'] = "serif"

def Collect_predictions_over_seeds(dataset_path:str, el:int, kshots:int, split:str='test') -> pd.DataFrame:
    """ Reads the files Predictions_{split}_*.csv written by Extract_prediction_with_validation_ds in
        {dataset_path}/{el}el/{kshots}kshots/Seed*_for_traintest/ and averages them over the seeds.
        returns one row per regularization strength with mean and std of the classical and nonclassical accuracy
    """
    pattern = f'{dataset_path}/{el}el/{kshots}kshots/Seed*_for_traintest/Predictions_{split}_*.csv'
    files = sorted(glob.glob(pattern))
    if len(files) == 0:
        raise Exception(f'Could not find any prediction file with {pattern}')
    seeds = [f.split('/Seed')[-1].split('_for_traintest')[0] for f in files]
    if len(set(seeds)) != len(seeds):
        raise Exception(f'More than one prediction file for one seed: {files}')
    df = pd.concat([pd.read_csv(f, header=0) for f in files])
    cl, ncl = f'classical_accuracy_{split}', f'nonclassical_accuracy_{split}'
    stats = df.groupby('regularization')[[cl, ncl]].agg(['mean', 'std', 'count'])
    stats = stats.fillna(0.) # std of a single value is NaN
    print(f'Averaged over {len(files)} seeds: {seeds}')
    return pd.DataFrame({'regularization': stats.index,
                         'cl_mean': stats[(cl, 'mean')].values, 'cl_std': stats[(cl, 'std')].values,
                         'ncl_mean': stats[(ncl, 'mean')].values, 'ncl_std': stats[(ncl, 'std')].values,
                         'num_seeds': stats[(cl, 'count')].values})

def Plot_Predictions_Averaged_over_Seeds(dataset_path:str, kshots:int, el:int=1, split:str='test',
                                         benchmark_path:str=None, benchmark_files:list=None, benchmark_labels:list=None,
                                         savepath:str=None, savename:str=None):
    """ Nonclassical over classical accuracy of the model with `el` encoding layers, averaged over all seeds.
        The shaded band is +-1 standard deviation (over the seeds) of the nonclassical accuracy.
        Optional benchmark curves are read like in Plot_Predictions_vs_TradBenchmark_MultipleEL (PlotPerformance.ipynb).
    """
    fig, ax = plt.subplots(figsize=[9,5])
    colors = ['navy', 'cornflowerblue', 'magenta', 'darkviolet']
    if benchmark_files is not None:
        for idx, (file, label) in enumerate(zip(benchmark_files, benchmark_labels)):
            data = pd.read_csv(f'{benchmark_path}/{kshots}kshots/{file}_{kshots}kshots.csv', header=None).to_numpy()
            ax.plot(data[:,1], data[:,2], ls='-.', c=colors[idx], label=label) # columns: tolerance, classical, nonclassical

    stats = Collect_predictions_over_seeds(dataset_path, el, kshots, split).sort_values('regularization')
    ax.plot(stats['cl_mean'], stats['ncl_mean'], marker='x', c='r', ms=10,
            label=f'model: {el}el, mean of {stats["num_seeds"].max()} seeds')
    #ax.fill_between(stats['cl_mean'], stats['ncl_mean'] - stats['ncl_std'], stats['ncl_mean'] + stats['ncl_std'],
    band = stats.sort_values('cl_mean')
    ax.fill_between(band.cl_mean, band.ncl_mean - band.ncl_std, band.ncl_mean + band.ncl_std,
                    color='r', alpha=0.2, linewidth=0, label=r'$\pm 1$ std over seeds')
    ax.set_xlabel('classical accuracy')
    ax.set_ylabel('nonclassical accuracy')
    fig.legend(loc='lower center', ncol=2, fontsize=18)
    plt.tight_layout(rect=(0, 0.2, 1, 1)) # leave room for the legend
    if savename is not None:
        plt.savefig(f'{savepath}/{savename}.pdf')
        plt.savefig(f'{savepath}/{savename}.svg')
    plt.show()
    return stats

from functools import partial

# N_detectors of the click datasets: ds15_8Bin has 8 bins; please fill in ds12_fixed_clicks
N_DETECTORS = {'ds15_8Bin': 8, 'ds12_fixed_clicks': None}

def Witnesses_for_dataset(dataset:str) -> dict:
    """ {name: (score_function, legend label)}, the same selection as cell 10 of PlotPerformance.ipynb """
    if dataset in N_DETECTORS:
        N = N_DETECTORS[dataset]
        if N is None: raise Exception(f'Set N_DETECTORS["{dataset}"]')
        return {'Binomial parameter':        (partial(bm.Binomial_scores, N_detectors=N), r'$Q_B$'),
                '3rd-order click witness':   (partial(bm.Order3Click_scores, N_detectors=N), r'$3^{rd}$ order'),
                'Generalized Klyshko (click)': (partial(bm.GeneralizedKlyshkoClick_scores, N_detectors=N), 'Gen. Klyshko')}
    witnesses = {'Mandel Q': (bm.MandelQ_scores, r'$Q_M$'),
                 '3rd-order witness': (bm.Order3_scores, r'$3^{rd}$ order'),
                 'Klyshko': (bm.Klyshko_scores, 'Klyshko')}
    if dataset == 'ds14_PNR':
        witnesses['Gen. Klyshko'] = (bm.Gen_Klyshko_scores_1_mode, 'Gen. Klyshko')
    elif dataset == 'ds16_6modes':
        witnesses = {'Gen. Klyshko': (bm.Gen_Klyshko_scores_6_modes, 'Gen. Klyshko'),
                     '2nd-order': (bm.Second_order_6_mode_scores, r'$2^{nd}$ order')}
    elif dataset != 'ds12_fixed':
        raise Exception(f'No witnesses defined for {dataset}')
    return witnesses

def Plot_Predictions_vs_TradBenchmark_MultipleEL(dataset:str, list_el:list, kshots:int, no_scheduler:bool=False,
                                                 split:str='test', witness_split:str='auto',
                                                 savepath:str=None, savename:str=None):
    """ Seed-averaged version of the notebook function: model curves for every number of encoding layers
        and the analytical witnesses, all with a +-1 std band over the seeds. """
    witnesses = Witnesses_for_dataset(dataset)
    fig, ax = plt.subplots(figsize=(9,5))
    #alpha = np.linspace(0.2, 1, len(list_el))
    
    # model: legend entries first
    model_colors = ['red', 'goldenrod']
    for i, el in enumerate(list_el):
        st = Collect_predictions_over_seeds(f'saved_params/{dataset}', el, kshots, split).sort_values('regularization')
        ax.plot(st.cl_mean, st.ncl_mean, marker='x', c=model_colors[i], ms=10, label=f'model: {el}el')
        band = st.sort_values('regularization')
        ax.fill_between(band.cl_mean, band.ncl_mean - band.ncl_std, band.ncl_mean + band.ncl_std, color=model_colors[i], alpha=0.15, lw=0)

    # analytical witnesses
    colors = ['navy', 'cornflowerblue', 'cyan']
    results = bm.Witness_performance_over_seeds(dataset, 1000*kshots, no_scheduler, split=witness_split,
                                                witnesses={k: v[0] for k, v in witnesses.items()})
    for c, (name, (_, label)) in zip(colors, witnesses.items()):
        df = results[name]
        ax.plot(df.cl_mean, df.ncl_mean, ls='-.', c=c, label=label)
        ax.fill_between(df.cl_mean, df.ncl_mean - df.ncl_std, df.ncl_mean + df.ncl_std, color=c, alpha=0.15, lw=0)

    ax.set_xlabel('classical accuracy'); ax.set_ylabel('nonclassical accuracy')
    ax.legend(loc='upper center', ncol=3)
    plt.tight_layout()
    if savename is not None:
        plt.savefig(f'{savepath}/{savename}.pdf'); plt.savefig(f'{savepath}/{savename}.svg')
    plt.show()

def Plot_Predictions_vs_TradBenchmark_MultipleEL_SingleSeed(dataset:str, list_el:list, kshots:int,
                                                            witness_split:str='train',
                                                            savepath:str=None, savename:str=None):
    """ For datasets with a single run (seed 0): model curves from the one Prediction*.csv per
        {el}el/{kshots}kshots folder (columns regularization, classical_accuracy, nonclassical_accuracy)
        and the analytical witnesses from the stored train/test file. No std bands. """
    dataset_path = f'saved_params/{dataset}'
    witnesses = Witnesses_for_dataset(dataset)
    fig, ax = plt.subplots(figsize=(9,5))
    alpha = np.linspace(0.2, 1, len(list_el))
    for i, el in enumerate(list_el):
        folder = f'{dataset_path}/{el}el/{kshots}kshots'
        csv_files = [f for f in os.listdir(folder) if f.startswith('Prediction')]
        if len(csv_files) != 1:
            raise Exception(f'Expected exactly one prediction file in {folder}, found {csv_files}')
        df = pd.read_csv(f'{folder}/{csv_files[0]}', header=0)
        #acc = np.unique(np.stack((df['classical_accuracy'], df['nonclassical_accuracy']), axis=-1), axis=0)  # drop duplicates, sorts by classical acc.
        acc = (df.sort_values('regularization')[['classical_accuracy', 'nonclassical_accuracy']]
                .drop_duplicates().to_numpy())     # drop repeated points, keep ascending regularization
        ax.plot(acc[:, 0], acc[:, 1], marker='x', c='r', ms=10, alpha=alpha[i], label=f'model: {el}el')
    
    if dataset == 'ds14_PNR':
        colors = ['navy', 'cornflowerblue', 'cyan', 'magenta']
    elif dataset == 'ds15_8Bin':
        colors = ['navy', 'cornflowerblue', 'magenta']
    elif dataset == 'ds16_6modes':
        colors = ['magenta', 'navy']
    results = bm.Witness_performance_over_seeds(dataset, 1000*kshots, split=witness_split,
                                                witnesses={k: v[0] for k, v in witnesses.items()})
    for c, (name, (_, label)) in zip(colors, witnesses.items()):
        df = results[name]#.sort_values('cl_mean')
        ax.plot(df.cl_mean, df.ncl_mean, ls='-.', c=c, label=label)
    ax.set_xlabel('classical accuracy'); ax.set_ylabel('nonclassical accuracy')
    ax.legend(loc='upper center', ncol=3)
    plt.tight_layout()
    if savename is not None:
        plt.savefig(f'{savepath}/{savename}.pdf'); plt.savefig(f'{savepath}/{savename}.svg')
    plt.show()

# coefficients of the model's decision rule  y = c1<n> + c2<n>^2 + c3<n^2> + c0  (y < 0: nonclassical)
DECISION_RULE_DS12_FIXED = dict(c1=-0.550410691745853, c2=-0.585211235477704,
                                c3=0.617844492434786, c0=-0.0168451693437147)

def Load_moments_all_splits(filepath:str) -> dict:
    """ <n>, <n^2> and their standard errors (std/sqrt(shots)) for every sample of the train, val and test split.
        returns a dict with arrays n, n2, n_err, n2_err, label (0: classical, 1: nonclassical) """
    out = {k: [] for k in ('n', 'n2', 'n_err', 'n2_err', 'label')}
    with h5py.File(filepath, 'r') as f:
        for split in ('train_ds', 'val_ds', 'test_ds'):
            x = np.array(f[f'{split}/images'], dtype=float)[:, 0, :] # (samples, shots)
            M = x.shape[-1]
            out['n'].append(x.mean(-1));       out['n_err'].append(x.std(-1, ddof=1)/np.sqrt(M))
            out['n2'].append((x**2).mean(-1)); out['n2_err'].append((x**2).std(-1, ddof=1)/np.sqrt(M))
            out['label'].append(np.array(f[f'{split}/labels']))
    return {k: np.concatenate(v) for k, v in out.items()}

def Plot_Decision_Rule_vs_MandelQ(filepath:str, rule:dict=DECISION_RULE_DS12_FIXED, zoom_nmax:float=4.,
                                  savepath:str=None, savename:str=None):
    """ <n^2> over <n> of all samples (train+val+test) of a single-mode dataset, with the Mandel-Q boundary
        <n^2> = <n> + <n>^2 and the boundary y=0 of the model's decision rule (hatched: classified nonclassical).
        Panel (b) zooms into <n> < zoom_nmax. Error bars are the standard errors of the sample means. """
    d = Load_moments_all_splits(filepath)
    rule_boundary = lambda n: -(rule['c1']*n + rule['c2']*n**2 + rule['c0'])/rule['c3'] # <n^2> where y=0
    mandel = lambda n: n + n**2

    fig, axs = plt.subplots(2, 1, figsize=(10, 6.5), gridspec_kw=dict(hspace=0.25))
    for ax, xmax in zip(axs, (d['n'].max()*1.02, zoom_nmax)):
        n_line = np.linspace(0, xmax, 400)
        ax.plot(n_line, mandel(n_line), c='tab:blue', lw=2, label='Mandel-Q')
        ax.plot(n_line, rule_boundary(n_line), c='m', lw=2, label="model's decision rule")
        ax.fill_between(n_line, -1e3, mandel(n_line), color='tab:blue', alpha=0.2, lw=0)
        ax.fill_between(n_line, -1e3, rule_boundary(n_line), facecolor='none', edgecolor='m', hatch='\\\\', lw=0, alpha=0.6)
        for lab, c, mk, name in ((0, 'orange', 'o', 'classical'), (1, 'purple', '*', 'nonclassical')):
            m = d['label'] == lab
            ax.errorbar(d['n'][m], d['n2'][m], xerr=d['n_err'][m], yerr=d['n2_err'][m], fmt=mk, c=c,
                        ms=8 if lab == 0 else 10, elinewidth=1.5, label=name)
        sel = d['n'] <= xmax
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.03*d['n2'][sel].max(), 1.05*d['n2'][sel].max())
        ax.set_ylabel(r'$\langle \hat{n}^2\rangle$')
    # grey box in (a) marking the zoomed region of (b)
    y0, y1 = axs[0].get_ylim()[0], axs[1].get_ylim()[1]
    axs[0].add_patch(Rectangle((0, y0), zoom_nmax, y1 - y0, fc='gray', alpha=0.4, ec='k', lw=1))
    axs[1].set_xlabel(r'$\langle \hat{n}\rangle$')
    for ax, t in zip(axs, ('(a)', '(b)')):
        ax.text(0.01, 0.95, t, transform=ax.transAxes, va='top', fontweight='bold')
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=2)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.98, bottom=0.27)
    if savename is not None:
        plt.savefig(f'{savepath}/{savename}.pdf'); plt.savefig(f'{savepath}/{savename}.svg')
    plt.show()
    return d

if __name__ == "__main__":
    dataset, kshots = sys.argv[1], int(sys.argv[2])

    Plot_Predictions_vs_TradBenchmark_MultipleEL_SingleSeed(dataset, [1, 2], kshots,
        savepath=f'saved_params/{dataset}', savename=f'Performance_{dataset}_{kshots}kshots_cyanKlyshko')

    # el = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    # path = f'saved_params/{dataset}'
    # Plot_Predictions_Averaged_over_Seeds(path, kshots, el, savepath=path,
    #                                      savename=f'Performance_{dataset}_{el}el_{kshots}kshots_AveragedOverSeeds_cyanKlyshko')
  
    # Plot_Predictions_vs_TradBenchmark_MultipleEL(dataset, list_el=[1, 2], kshots=1,
    #                                         no_scheduler=True,
    #                                         savepath=f'saved_params/{dataset}',
    #                                         savename=f'Performance_without_scheduler_{dataset}_{kshots}kshots_cyanKlyshko')
    
    # Plot_Decision_Rule_vs_MandelQ(f'saved_params/{dataset}/train_test_{dataset}_M1000_SEED80_no_scheduler.hdf5',
    #                               savepath=f'saved_params/{dataset}', savename=f'DecisionRule_vs_MandelQ_{dataset}')