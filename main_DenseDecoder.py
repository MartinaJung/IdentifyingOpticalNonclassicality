import numpy as np
import jax, h5py, sys, os
import jax.numpy as jnp
from absl import flags, app
from flax import linen as nn
jax.config.update("jax_enable_x64", True)
import matplotlib.pyplot as plt
import hyperparams
FLAGS = flags.FLAGS
app.parse_flags_with_usage(['.'])

rng = jax.random.PRNGKey(0)
rng, init_rng = jax.random.split(rng)

from train_DenseDecoder import *

plt.rcParams['text.usetex'] = True
plt.rcParams['font.size'] = 20
plt.rcParams['font.family'] = "serif"

######################################
#
# Load ds & initialize model
#
######################################

def load_datasets(current_ds:str, seed:int=0)->(dict,dict,dict):
    """ Loads the dataset and splits it randomly (60/20/20) into train, validation and test set.
        The seed only controls the split; initialization and training keep their fixed keys.
    """
    DATASET_PATH = "datasets/" + current_ds
    DATAFILE = f'/{current_ds}_train_{int(FLAGS.shots/1000)}kshots.npz'
    ds = get_h5py_ds(DATASET_PATH+DATAFILE)
    train_ds, val_ds, test_ds = get_train_val_test_set(ds, jax.random.PRNGKey(seed), 0.6, 0.2)
    if jnp.shape(jnp.array(train_ds['images']))[1]!= FLAGS.modes:
        num_modes_ds = jnp.shape(jnp.array(train_ds["images"]))[1]
        raise Exception(f'Please set FLAGS.modes to {num_modes_ds}')
    return train_ds, val_ds, test_ds

def initialize_model():
    QuAttnNet = PreSymbolicRegressionNet(num_modes=FLAGS.modes, 
                                        num_layers=FLAGS.num_encode_layers)
    opt, state, params = create_train_state(init_rng, QuAttnNet,
                            num_modes=FLAGS.modes,
                            num_layers=FLAGS.num_encode_layers,
                            learning_rate=FLAGS.learning_rate)
    return opt, state, params, QuAttnNet

def save_train_test_ds_as_hdf5(current_ds:str, train_ds:dict, val_ds:dict, test_ds:dict, seed:int=0):
    SAVENAME = 'saved_params/' + current_ds + '/train_test_' + current_ds + \
        f"_M{FLAGS.shots}_SEED{seed}.hdf5"
    os.makedirs(os.path.dirname(SAVENAME), exist_ok=True)
    try:
        with h5py.File(SAVENAME, "x") as f:
            for name, ds in (('train_ds', train_ds), ('val_ds', val_ds), ('test_ds', test_ds)):
                f.create_dataset(f"{name}/images", data = ds['images'])
                f.create_dataset(f"{name}/labels", data = ds['labels'])
        print('Saved train, validation and test dataset in:', SAVENAME)
    except FileExistsError:
        print('Train, validation and test dataset already exist. Won\'t save them again.')
    return 0

######################################
#
# Save predictions
#
######################################

def save_encoder_outputs_and_predictions(QuAttnNet, params, train_ds, current_ds, regularization, suppress_k, *FILENAME, seed:int=0):
    doc = {"SHOTS": FLAGS.shots, "MINIBATCH_SIZE": get_batch_size(len(train_ds['labels'])),
        "MODES": FLAGS.modes, "LEARNING_RATE": FLAGS.learning_rate,
        "NUM_ENCODE_LAYERS": FLAGS.num_encode_layers,
        "REGULARIZATION": regularization, "SUPPRESSING_K": suppress_k, "SEED": seed}
    doc.update({"DECODER_LAYER_DIMS": FLAGS.layer_dims})
    layer_dims = '_'.join(map(str, FLAGS.layer_dims))
    enc_outputs, preds_unnorm, true_labels = get_predictions_and_encoder_outputs(QuAttnNet,params, train_ds, regularization, suppress_k)
    SAVING_PATH = "PolynomialRegression/EncoderOutputsAndModelsPrediction/" \
            + current_ds + f"/{FLAGS.num_encode_layers}el/{int(FLAGS.shots/1000)}kshots"
    if len(FILENAME) == 0:
        FILENAME = f"/InputForSymbolicRegressionRGZN{regularization}_SEED{seed}_M{FLAGS.shots}_epochs{FLAGS.epochs}"\
            + f"_BatchGD_lr{FLAGS.learning_rate}_{layer_dims}.hdf5"
    else:
        FILENAME=FILENAME[0]
    os.makedirs(SAVING_PATH, exist_ok=True)
    with h5py.File(SAVING_PATH + FILENAME, "w") as f:
        f.create_dataset("encoder_corrs", data=enc_outputs)
        f.create_dataset("predictions", data=preds_unnorm)
        f.create_dataset("true_labels", data=true_labels)
        f.create_dataset("best_epoch", data=FLAGS.epochs)
        f.attrs.update(doc)
    print('saved inputs for polynomial regression in', FILENAME)

    SAVING_PATH = "saved_params/" + current_ds + f"/{FLAGS.num_encode_layers}el/{int(FLAGS.shots/1000)}kshots" \
            + "/dense_decoder"
    RESULTS_FILENAME = f"/Results_{current_ds}_RGZN{regularization}_BatchGD_lr{FLAGS.learning_rate}"\
            + f"_{int(FLAGS.shots/1000)}kshots_BestTrainEpoch_{layer_dims}.hdf5"
    return 0

#def save_predictions(params:dict,
#                    permu:jnp.array, 
#                    classical_accuracy:jnp.array, 
#                    nonclassical_accuracy:jnp.array, 
#                    current_ds:str, 
#                    regularization:float, 
#                    suppress_k:float, 
#                    *RESULTS_FILENAME:str):
#    doc = {"SHOTS": FLAGS.shots, "MINIBATCH_SIZE": FLAGS.batch_size,
#        "MODES": FLAGS.modes, "LEARNING_RATE": FLAGS.learning_rate,
#        "NUM_ENCODE_LAYERS": FLAGS.num_encode_layers,
#        "REGULARIZATION": regularization, "SUPPRESSING_K": suppress_k}
#    SAVING_PATH = f"saved_params/{current_ds}/{FLAGS.num_encode_layers}el/{int(FLAGS.shots/1000)}kshots/"
#    if len(RESULTS_FILENAME)==0:
#        RESULTS_FILENAME = f"/Results_{current_ds}_RGZN{regularization}_BatchGD_lr{FLAGS.learning_rate}"\
#                + f"_{int(FLAGS.shots/1000)}kshots_BestTrainEpoch.hdf5"
#    else:
#        RESULTS_FILENAME=RESULTS_FILENAME[0]
#    # SAVE OPTIMAL PARAMETERS AND PERFORMANCE
#    with h5py.File(SAVING_PATH + RESULTS_FILENAME, "w") as f:
#        for key in params:
#            try:
#                f.create_dataset(key, data=params[key])
#            except:
#                for idx, element in enumerate(params[key]):
#                    f.create_dataset(key + "/layer" + str(idx), data=element)

#        f.create_dataset("cl_accuracy", data=round(classical_accuracy,4))
#        f.create_dataset("ncl_accuracy", data=round(nonclassical_accuracy,4))
#        f.create_dataset("best_epoch", data=FLAGS.epochs)
#        f.attrs.update(doc)
#    print(f'Saved accuracy and best epoch in {RESULTS_FILENAME}')
#    return 0

######################################
#
# Train model for FLAGS.epochs epochs
#
######################################

def main_training(rng,opt,state,params,QuAttnNet, epochs, train_ds, test_ds,regularization, suppress_k, val_ds=None) -> dict:
    """ Trains for `epochs` epochs and evaluates every 5th epoch.
        returns dict with
            'params', 'state',
            'accuracy': {'train','val','test'}  # arrays, one value per recorded epoch ('val' only if val_ds is given)
            'loss':     {'train','val','test'}
            'cl_accuracy', 'ncl_accuracy', 'lr_scale',
            'recorded_epochs'
    """
    datasets = {'val': val_ds, 'test': test_ds}
    datasets = {k: v for k, v in datasets.items() if v is not None}
    history = {'accuracy': {k: [] for k in ['train', *datasets]},
               'loss':     {k: [] for k in ['train', *datasets]}}
    cl_accuracy, ncl_accuracy, lr_scale_history, recorded_epochs = [], [], [], []

    for epoch in range(1, epochs + 1):
        rng, input_rng = jax.random.split(rng)

        state, params, train_loss, train_accuracy = train_test_epoch(opt, state, QuAttnNet,params,train_ds, input_rng,
                                            'train', regularization, suppress_k)

        if epoch % 5 == 0:
            recorded_epochs.append(epoch)
            history['accuracy']['train'].append(train_accuracy)
            history['loss']['train'].append(train_loss)
            for name, ds in datasets.items():
                loss, accuracy = train_test_epoch(opt, state, QuAttnNet, params, ds, input_rng,
                                                  name, regularization, suppress_k)
                history['loss'][name].append(loss)
                history['accuracy'][name].append(accuracy)
            lr_scale = optax.tree.get(state, "scale")
            lr_scale_history.append(lr_scale)

            class_pred, non_class_pred = get_prediction_distribution(QuAttnNet,params, train_ds, regularization, suppress_k)
            cl_accuracy.append(jnp.sum(class_pred < 0.500)/len(class_pred))
            ncl_accuracy.append(jnp.sum(non_class_pred > 0.500)/len(non_class_pred))
            print(f"epoch {epoch} accuracy: " + ", ".join(f"{k} {history['accuracy'][k][-1]:.4f}" for k in history['accuracy'])
                  + f", lr scale: {lr_scale}")
    print(f'Finished with epochs!')
    return {'params': params, 'state': state,
            'accuracy': {k: jnp.array(v) for k, v in history['accuracy'].items()},
            'loss':     {k: jnp.array(v) for k, v in history['loss'].items()},
            'cl_accuracy': jnp.array(cl_accuracy), 'ncl_accuracy': jnp.array(ncl_accuracy),
            'lr_scale': lr_scale_history, 'recorded_epochs': jnp.array(recorded_epochs)}

###########################################
#
# Fix current dataset
# Initialize regularization strength
# Initialize regularization for K params
#
###########################################

if __name__ == "__main__":
    Current_dataset= sys.argv[1]
    regularization = float(sys.argv[2])
    suppress_k = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0 # seed of the train/val/test split
    print('the regularization is: {}'.format(regularization))
    print('the suppressing factor is: {}'.format(suppress_k))
    print('the seed of the train/val/test split is: {}'.format(seed))

    train_ds, val_ds, test_ds = load_datasets(Current_dataset, seed)
    save_train_test_ds_as_hdf5(Current_dataset, train_ds, val_ds, test_ds, seed)
    opt, state, params, QuAttnNet = initialize_model()
    print(f'parameters have shapes:', jax.tree_util.tree_map(lambda x: x.shape, params))

    results = main_training(rng, opt, state, params, QuAttnNet, FLAGS.epochs,
                            train_ds, test_ds, regularization, suppress_k, val_ds=val_ds)
    params, state = results['params'], results['state']
    best_epoch = FLAGS.epochs
    classical_accuracy = results['cl_accuracy'][-1]
    nonclassical_accuracy = results['ncl_accuracy'][-1]
    print(f"final accuracy (train/val/test): "
          f"{results['accuracy']['train'][-1]:.4f} / {results['accuracy']['val'][-1]:.4f} / {results['accuracy']['test'][-1]:.4f}")
    print(f'classical accuracy: {classical_accuracy}')
    print(f'nonclassical accuracy: {nonclassical_accuracy}\n')

    save_encoder_outputs_and_predictions(QuAttnNet, params, train_ds, Current_dataset, regularization, suppress_k, seed=seed)
