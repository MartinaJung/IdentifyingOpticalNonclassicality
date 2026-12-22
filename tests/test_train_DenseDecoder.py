import jax, os, sys
import jax.numpy as jnp
import numpy as np
from jax import random
from flax import linen as nn
import pytest

SCRIPTPATH = os.path.abspath(__file__)
REPODIR = os.path.split(os.path.split(SCRIPTPATH)[0])[0]
sys.path.append(REPODIR)

from train_DenseDecoder import *
from model_DenseDecoder import *

rng = jax.random.PRNGKey(0)
rng, init_rng = jax.random.split(rng)

# test update
@pytest.mark.parametrize("ds",[
    "ds15_8Bin",
    "ds12_fixed",
    "ds14_PNR",
    "ds16_6modes"
    ])

def test_h5py_ds(ds):
    DATAFILE=f'{ds}_train_1kshots.npz'
    ds5 = get_h5py_ds(f"./datasets/{ds}/"+DATAFILE)
    assert jnp.array(ds5['images']).shape[-1]==1000
    assert jnp.array(ds5['labels']).shape[0]==jnp.array(ds5['images']).shape[0]
    # test get_train_test_ds
    train_ds, test_ds=get_train_test_set(ds5, rng, 0.8)
    assert jnp.array(train_ds['images']).shape[-1]==1000
    assert jnp.array(train_ds['labels']).shape[0]==jnp.array(train_ds['images']).shape[0]

def test_create_train_state():
    QuAttnNet = PreSymbolicRegressionNet(num_modes=FLAGS.modes, 
                                    num_layers=FLAGS.num_encode_layers,
                                    )
    
    opt, state, params = create_train_state(init_rng, QuAttnNet,
                           num_modes=FLAGS.modes,
                           num_layers=FLAGS.num_encode_layers,
                           learning_rate=FLAGS.learning_rate)
    layer_dims = list(map(int, FLAGS.layer_dims))
    params_model = QuAttnNet.init_params(layer_dims,init_rng,FLAGS.modes,FLAGS.num_encode_layers)['params']

    for key in params:
        if key not in ['weights_decoder', 'bias_decoder']:
            assert (jnp.array(params[key]).shape == jnp.array(params_model[key]).shape)
            if key != 'theta':
                assert (jnp.isclose(jnp.array(params[key]),jnp.array(params_model[key]))).all()
        else:
            for idx, k in enumerate(params[key]):
                assert (jnp.array(k).shape == jnp.array(params_model[key][idx]).shape)
                assert (jnp.isclose(jnp.array(k),params_model[key][idx])).all()

def test_hyperparams():
    assert PATIENCE == 10
    assert COOLDOWN == 0
    assert FACTOR == 0.5
    assert RTOL == 1e-4
    assert ACCUMULATION_SIZE == 39
    
###############################################
#
# test updates
# 
###############################################

@pytest.fixture
def optimizer_state():
    QuAttnNet = PreSymbolicRegressionNet(num_modes=FLAGS.modes, 
                                    num_layers=FLAGS.num_encode_layers,
                                   )
    opt, state, params = create_train_state(init_rng, QuAttnNet,
                           num_modes=FLAGS.modes,
                           num_layers=FLAGS.num_encode_layers,
                           learning_rate=FLAGS.learning_rate)
    return opt, state, params, QuAttnNet

@pytest.fixture
def get_train_ds15():
    DATAFILE=f'ds15_8Bin_train_1kshots.npz'
    ds5 = get_h5py_ds(f"./datasets/ds15_8Bin/"+DATAFILE)
    train_ds, test_ds=get_train_test_set(ds5, rng, 0.8)
    return train_ds, test_ds

@pytest.mark.parametrize("regu, suppress_k",[
    (0.,0.),
    (0.1,0),
    (0.,0.1),
    (0.1,0.1)
    ])

def test_train_test_epoch(optimizer_state, get_train_ds15, regu, suppress_k):
    train_ds, test_ds = get_train_ds15
    opt, state, params, QuAttnNet = optimizer_state
    state, new_params, train_loss, train_accuracy = train_test_epoch(opt, state, QuAttnNet,
                                        params,train_ds, rng,
                                        'train', regu, suppress_k)
    test_loss, test_accuracy = train_test_epoch(opt, state, QuAttnNet,params, test_ds, rng, 
                                        'test', regu, suppress_k)
    for key in params:
        assert jax.tree_util.tree_map(lambda x,y: x.shape==y.shape, params, new_params)[key]
    
    # TODO: Test update (what is happening behind the curtain?)
    # cum_grads = {}
    # for idx, x in enumerate(train_ds['images']):
    #     grads, loss, accuracy, logits=apply_model(params, x, train_ds['labels'][idx], QuAttnNet, 0.,0.)
    #     if idx==0:
    #         for key in grads:
    #             cum_grads[key]=-grads[key]/39
    #     else:
    #         for key in grads:
    #             cum_grads[key]+=-grads[key]/39
    # params_manually_updated = optax.apply_updates(params,cum_grads)
    # print('manually updated params:', params_manually_updated['theta'])
    # for key in params:
    #     assert jnp.isclose(params_manually_updated[key], new_params[key]).all()
@pytest.mark.parametrize("regu, suppress_k",[
    (0.,0.),
    (0.1,0),
    (0.,0.1),
    (0.1,0.1)
    ])

def test_get_prediction_distribution(get_train_ds15,optimizer_state, regu, suppress_k):
    train_ds, test_ds = get_train_ds15
    opt, state, params, QuAttnNet = optimizer_state
    cl_preds, noncl_preds = get_prediction_distribution(QuAttnNet, params, train_ds, regu, suppress_k)
    assert len(cl_preds)+len(noncl_preds) == len(train_ds['labels'])
    encoder_out, preds, true_labels = get_predictions_and_encoder_outputs(QuAttnNet,params, train_ds, regu, suppress_k)
    assert len(preds) == len(cl_preds)+len(noncl_preds)


def test_get_train_val_test_set():
    ds5 = get_h5py_ds("./datasets/ds15_8Bin/ds15_8Bin_train_1kshots.npz")
    n = len(ds5['labels'])
    train_ds, val_ds, test_ds = get_train_val_test_set(ds5, rng, 0.6, 0.2)
    assert len(train_ds['labels']) == int(0.6*n)
    assert len(val_ds['labels']) == int(0.2*n)
    assert len(train_ds['labels']) + len(val_ds['labels']) + len(test_ds['labels']) == n
    for d in (train_ds, val_ds, test_ds):
        assert len(d['images']) == len(d['labels'])
    # disjoint and complete: every sample ends up in exactly one set
    all_imgs = np.concatenate([np.array(d['images']) for d in (train_ds, val_ds, test_ds)])
    assert np.array_equal(np.sort(all_imgs, axis=0), np.sort(np.array(ds5['images']), axis=0))
    with pytest.raises(ValueError):
        get_train_val_test_set(ds5, rng, 0.8, 0.3)


def test_train_test_epoch_val_phase_and_batch_size(optimizer_state):
    from absl.testing import flagsaver
    ds5 = get_h5py_ds("./datasets/ds15_8Bin/ds15_8Bin_train_1kshots.npz")
    train_ds, val_ds, test_ds = get_train_val_test_set(ds5, rng, 0.6, 0.2)
    opt, state, params, QuAttnNet = optimizer_state
    # 'val' phase evaluates without updating, identical to 'test' on the same data
    val_loss, val_acc = train_test_epoch(opt, state, QuAttnNet, params, val_ds, rng, 'val', 0., 0.)
    val_loss2, val_acc2 = train_test_epoch(opt, state, QuAttnNet, params, val_ds, rng, 'test', 0., 0.)
    assert np.isclose(val_loss, val_loss2) and np.isclose(val_acc, val_acc2)
    # a batch size dividing the training set must not break the evaluation of val/test sets of other size
    # (the 60% training set has 29 samples, a prime number -> cut it to 28 = 7 minibatches of 4)
    train_ds = {'images': train_ds['images'][:28], 'labels': train_ds['labels'][:28]}
    assert len(val_ds['labels']) % 4 != 0
    with flagsaver.flagsaver(batch_size=4):
        _, _, train_loss, _ = train_test_epoch(opt, state, QuAttnNet, params, train_ds, rng, 'train', 0., 0.)
        train_test_epoch(opt, state, QuAttnNet, params, val_ds, rng, 'val', 0., 0.)
        train_test_epoch(opt, state, QuAttnNet, params, test_ds, rng, 'test', 0., 0.)
