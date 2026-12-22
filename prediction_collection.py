import h5py, os, sys
from absl import flags, app
import hyperparams
import numpy as np
import csv, glob
import pandas as pd

FLAGS = flags.FLAGS
app.parse_flags_with_usage(['.'])
dataset = sys.argv[1]
try:
    SEED = sys.argv[2]
except IndexError:
    raise Exception('Please provide a second argument for the SEED')


print(dataset)

def Table_of_coefficients_single_mode(SEARCH_PATH, kshots, num_encode_layers, saving_file_name):
    if FLAGS.modes > 1:
        raise Exception('Pardon, this code only works for a single mode')
    Files = os.listdir(SEARCH_PATH)
    FILENAME = [fi for fi in Files if (f'Results_{dataset}' in fi and f'lr0.01_{kshots}kshots' in fi)]
    regularization = []
    best_epochs = []
    intercept = []
    coefficients = []
    for file in FILENAME:
        encoder_weight = []
        with h5py.File(SEARCH_PATH + "/" + file, 'r') as fp:
            theta = np.array(fp["theta"])
            best_epochs.append(np.array(fp['best_epoch']))
            intercept.append(float(np.array(fp['intercept'])))
            num_encode_layers = int(fp.attrs['NUM_ENCODE_LAYERS'])
            for i in range(num_encode_layers):
                encoder_weight.append(np.array(fp[f'k{i}']))
            if num_encode_layers >=1:
                regularization.append(fp.attrs['REGULARIZATION'])
            else:
                regularization.append((file.partition("_Batch")[0]).partition("RGZN")[-1])
        encoder_weights = np.array(encoder_weight)

        k_vector = [1.]*(num_encode_layers+1)
        for n in range(num_encode_layers):
            max_exp = int((num_encode_layers+1)/(n+2))
            for ex in range(1, max_exp+1):
                tmp = 1.
                for n1 in range(n+1):
                    tmp*=encoder_weights[n1][0][0]
                k_vector.append(tmp**ex)
        # check partner terms of x0
        for m in range(1, num_encode_layers+1):
                if m+2 <= num_encode_layers+1:
                    k_vector.append(encoder_weights[m-1][0][0])
        k_vector = np.array(k_vector)
        coefficients.append(np.multiply(theta, k_vector))

    regularization = np.array(regularization)
    coefficients = np.array(coefficients).reshape((len(regularization), -1))
    intercept = np.array(intercept)
    best_epochs = np.array(best_epochs)
    if num_encode_layers == 1:
        data = pd.DataFrame(
            {'regularization': regularization,
            'suppress_k': np.zeros(len(regularization)),
            'x0':coefficients[:,0],
            'x0**2':coefficients[:,1],
            'x1':coefficients[:,2],
            'intercept':intercept,
            'best_epoch':best_epochs})
    elif num_encode_layers == 2:
        data = pd.DataFrame(
            {'regularization': regularization,
            'suppress_k': np.zeros(len(regularization)),
            'x0':coefficients[:,0],
            'x0**2':coefficients[:,1],
            'x0**3':coefficients[:,2],
            'x1': coefficients[:,3],
            'x2':coefficients[:,4],
            'x0*x1': coefficients[:,5],
            'intercept':intercept,
            'best_epoch':best_epochs})
    elif num_encode_layers == 3:
        data = pd.DataFrame(
            {'regularization': regularization,
            'suppress_k': np.zeros(len(regularization)),
            'x0':coefficients[:,0],
            'x0**2':coefficients[:,1],
            'x0**3':coefficients[:,2],
            'x0**4': coefficients[:,3],
            'x1':coefficients[:,4],
            'x1**2': coefficients[:,5],
            'x2':coefficients[:,6],
            'x3': coefficients[:,7],
            'x0*x1': coefficients[:,8],
            'x0*x2': coefficients[:,9],
            'x0**2*x1': coefficients[:,10],
            'intercept': intercept,
            'best_epoch': best_epochs})
    data_sorted = data.sort_values('regularization')
    data_sorted.to_csv(f'{SEARCH_PATH}/{saving_file_name}')
    print(f'Saved the coefficients in file {saving_file_name}')
    return 0

def Compare_to_MandelQ(df: pd.DataFrame) -> pd.DataFrame:
    """ Compares the learned decision rule (table of Table_of_coefficients_single_mode) to the Mandel Q parameter.
        Mandel Q < 0  <=>  <n^2> - <n>^2 - <n> < 0, i.e. (x0, x0**2, x1, intercept) ∝ (-1, -1, +1, 0) with a positive
        factor; all higher-order terms (x0**3, x2, x0*x1) vanish.
        The coefficients are normalized by the x1 coefficient (has to be > 0, otherwise the classification is flipped)
        and the euclidean distance to the Mandel Q rule is added as column 'dist_to_MandelQ'.
    """
    out = df.copy()
    c = df['x1'].astype(float)
    terms = [t for t in df.columns if t in ('x0','x0**2','x0**3','x2','x0*x1','intercept')]
    target = {'x0': -1., 'x0**2': -1., 'intercept': 0.} # all other terms: 0
    for t in terms:
        out[f'{t}/x1'] = df[t].astype(float) / c
    out['dist_to_MandelQ'] = np.sqrt(sum((out[f'{t}/x1'] - target.get(t, 0.))**2 for t in terms))
    out.loc[c <= 0, 'dist_to_MandelQ'] = np.nan # a negative x1 flips classical and nonclassical: never Mandel Q
    return out.sort_values('dist_to_MandelQ')

def Collect_MandelQ_distances(dataset:str, el:int, kshots:int) -> pd.DataFrame:
    """ Extracts the learned coefficients in every saved_params/{dataset}/{el}el/{kshots}kshots/Seed*_for_traintest
        directory (Table_of_coefficients_single_mode) and compares them to the Mandel Q parameter (Compare_to_MandelQ).
        el = number of encoding layers (set manually, not via FLAGS)
        returns one table with the column 'seed' and the distance to Mandel Q for every seed and regularization
    """
    base = f"saved_params/{dataset}/{el}el/{kshots}kshots"
    tables = []
    for seed_dir in sorted(glob.glob(f"{base}/Seed*_for_traintest")):
        seed = int(seed_dir.split("/Seed")[-1].split("_for_traintest")[0])
        if not any(f.startswith(f"Results_{dataset}") for f in os.listdir(seed_dir)):
            print(f"no result files for seed {seed}, skipped")
            continue
        savename = f"coefficients_{dataset}_SEED{seed}.csv"
        Table_of_coefficients_single_mode(seed_dir, kshots, el, savename)
        df = Compare_to_MandelQ(pd.read_csv(f"{seed_dir}/{savename}", index_col=0))
        df.insert(0, "seed", seed)
        tables.append(df)
    if len(tables) == 0:
        raise Exception(f"Could not find any results in {base}")
    return pd.concat(tables, ignore_index=True)

# Extract predictions
def Extract_prediction_no_validation_ds(PATH, min_regu, max_regu):
    regularization = []
    files = os.listdir(PATH)
    cl_accuracy = []
    ncl_accuracy = []
    best_epoch = []
    lr = []
    for regu in np.arange(min_regu, max_regu, 0.1):
        regu_str = np.format_float_positional(regu,unique=False, precision=1)
        
        FILENAME = [fi for fi in files if ("RGZN" + regu_str in fi)]
        if len(FILENAME)==1:
            regularization.append(regu)
            print(f'Found file {FILENAME}')
            with h5py.File(PATH + "/" + FILENAME[0], "r") as f:
                cl_accuracy.append( np.round(np.array(f['cl_accuracy']),4) )
                ncl_accuracy.append( np.round(np.array(f['ncl_accuracy']),4) )
                best_epoch.append( np.array(f['best_epoch'], dtype='int32') )
                lr = f.attrs["LEARNING_RATE"]
        else:
            print(f'Could not find regularization {regu}')
    df = pd.DataFrame(
        {'regularization': np.round(regularization,1),
        'suppress_k': np.zeros(len(regularization)),
        'classical_accuracy': np.array(cl_accuracy),
        'nonclassical_accuracy': np.array(ncl_accuracy),
        'best_epoch': np.array(best_epoch, dtype='int32')})
    SAVENAME = f'Predictions_{dataset}_lr{lr}_{FLAGS.num_encode_layers}el_max{FLAGS.epochs}epochs.csv'
    df.to_csv(PATH + "/" + SAVENAME)
    
    print(f'Saved the cl-vs ncl accuracy in file {SAVENAME}')
    return 0

_NOT_PARAMS = ('cl_accuracy', 'ncl_accuracy', 'best_epoch') # entries of the results file that are no model parameters

def load_split(dataset:str, seed:int, split:str='val') -> dict:
    """ Loads the 'train', 'val' or 'test' set saved by save_train_test_ds_as_hdf5 in main_AlCla.py """
    suffix = '' if FLAGS.reduce_on_plateau else '_no_scheduler'
    FILE = f"saved_params/{dataset}/train_test_{dataset}_M{FLAGS.shots}_SEED{seed}{suffix}.hdf5"
    with h5py.File(FILE, 'r') as f:
        return {'images': np.array(f[f'{split}_ds/images']), 'labels': np.array(f[f'{split}_ds/labels'])}

def load_params(file:str, permu) -> tuple:
    """ Reads the model parameters saved by save_predictions in main_AlCla.py.
        'theta' was saved reshuffled with permu, hence it has to be un-shuffled again (inverse permutation).
        returns params, best_epoch, learning rate, regularization, suppress_k
    """
    import jax.numpy as jnp
    params = {}
    with h5py.File(file, 'r') as f:
        for key in f.keys():
            if key not in _NOT_PARAMS:
                params[key] = jnp.array(f[key])
        params['theta'] = params['theta'][np.argsort(np.array(permu))]
        lr, regu, suppress_k = f.attrs['LEARNING_RATE'], f.attrs['REGULARIZATION'], f.attrs['SUPPRESSING_K']
        best_epoch = int(np.array(f['best_epoch']))
    return params, best_epoch, lr, regu, suppress_k

def Extract_prediction_with_validation_ds(PATH:str, dataset:str, seed:int, min_regu:float, max_regu:float, split:str='val'):
    """ Evaluates the best parameters (selected on the validation set during training and saved in the hdf5
        files in PATH) on the validation set (split='val'; split='test' works, too).
        Use if FLAGS.reduce_on_plateau == False. Otherwise use Extract_prediction_no_validation_ds.
    """
    import jax, jax.numpy as jnp
    from main_AlCla import initialize_model # imported here to keep the no-validation case light-weight
    from train_AlCla import train_test_epoch, get_prediction_distribution
    _, _, _, permu, QuAttnNet = initialize_model()
    ds = load_split(dataset, seed, split)
    files = os.listdir(PATH)
    rows, lr = [], None
    for regu in np.arange(min_regu, max_regu, 0.1):
        regu_str = np.format_float_positional(regu, unique=False, precision=1)
        FILENAME = [fi for fi in files if ("RGZN" + regu_str in fi) and fi.endswith(f"SEED{seed}.hdf5")
                    and (("no_scheduler" in fi) == (not FLAGS.reduce_on_plateau))]
        if len(FILENAME) != 1:
            print(f'Could not find (a unique file for) regularization {regu_str}: {FILENAME}')
            continue
        print(f'Found file {FILENAME}')
        params, best_epoch, lr, regu_file, suppress_k = load_params(PATH + "/" + FILENAME[0], permu)
        loss, accuracy = train_test_epoch(None, None, QuAttnNet, params, ds, jax.random.PRNGKey(0),
                                          'test', float(regu_file), float(suppress_k)) # 'test': evaluation only
        class_pred, non_class_pred = get_prediction_distribution(QuAttnNet, params, ds, float(regu_file), float(suppress_k))
        rows.append({'regularization': np.round(regu, 1),
                     'suppress_k': suppress_k,
                     f'{split}_loss': np.round(float(loss), 4),
                     f'{split}_accuracy': np.round(float(accuracy), 4),
                     f'classical_accuracy_{split}': np.round(float(jnp.mean(class_pred < 0.5)), 4),
                     f'nonclassical_accuracy_{split}': np.round(float(jnp.mean(non_class_pred > 0.5)), 4),
                     'best_epoch': best_epoch})
    df = pd.DataFrame(rows)
    SAVENAME = f'Predictions_{split}_{dataset}_lr{lr}_{FLAGS.num_encode_layers}el_max{FLAGS.epochs}epochs_SEED{seed}.csv'
    df.to_csv(PATH + "/" + SAVENAME)
    print(f'Saved the {split} predictions in file {SAVENAME}')
    return df

PATH = "saved_params/" + dataset + f"/{FLAGS.num_encode_layers}el/{int(FLAGS.shots/1000)}kshots/"


# PATH_SEED = PATH + f'Seed{SEED}_for_traintest/'
# if FLAGS.reduce_on_plateau:   # (i) scheduler: final parameters, accuracies already in the hdf5 files
#     Extract_prediction_no_validation_ds(PATH=PATH_SEED, min_regu=0.0, max_regu=2.9)
# else:                         # (ii) best epoch chosen on the validation set
#     Extract_prediction_with_validation_ds(PATH_SEED, dataset, int(SEED), min_regu=0.0, max_regu=2.9, split='test')


# Extract the learned coefficients of all seeds and compare them to the Mandel Q parameter (el is set manually)
all_seeds = Collect_MandelQ_distances(dataset, el=1, kshots=int(FLAGS.shots/1000))
best = all_seeds.loc[all_seeds.groupby("seed")["dist_to_MandelQ"].idxmin(),
                     ["seed", "regularization", "x0/x1", "x0**2/x1", "intercept/x1", "dist_to_MandelQ"]]
summary = all_seeds.groupby("regularization")["dist_to_MandelQ"].agg(["mean", "std", "min", "count"])

print(best.to_string(index=False))                 # closest setting to Mandel Q for each seed
print(summary.sort_values("mean").head())          # regularization strengths closest to Mandel Q on average
print(all_seeds.loc[all_seeds["dist_to_MandelQ"].idxmin()])   # the overall closest case, with all coefficients