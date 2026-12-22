import jax, os, sys
import jax.numpy as jnp
import numpy as np
from jax import random
from flax import linen as nn
import pytest
from absl.testing import flagsaver

SCRIPTPATH = os.path.abspath(__file__)
REPODIR = os.path.split(os.path.split(SCRIPTPATH)[0])[0]
sys.path.append(REPODIR)

rng = jax.random.PRNGKey(0)
rng, init_rng = jax.random.split(rng)

from main_DenseDecoder import *
from model_DenseDecoder import *

def test_load_datasets():
    if FLAGS.modes==1:
        with pytest.raises(Exception,match=f"Please set FLAGS.modes to 6"):
            _,_,_=load_datasets('ds16_6modes')
    elif FLAGS.modes==6:
        with pytest.raises(Exception,match=f"Please set FLAGS.modes to 1"):
            _,_,_=load_datasets('ds15_8Bin')

def test_load_datasets_split_and_seed():
    ds = 'ds15_8Bin' if FLAGS.modes==1 else 'ds16_6modes'
    train_a, val_a, test_a = load_datasets(ds, seed=1)
    train_b, val_b, test_b = load_datasets(ds, seed=1)
    train_c, _, _ = load_datasets(ds, seed=2)
    n = len(train_a['labels'])+len(val_a['labels'])+len(test_a['labels'])
    assert len(train_a['labels']) == int(0.6*n)
    assert len(val_a['labels']) == int(0.2*n)
    assert np.array_equal(np.array(train_a['images']), np.array(train_b['images'])) # same seed -> same split
    assert not np.array_equal(np.array(train_a['images']), np.array(train_c['images'])) # other seed -> other split

def test_get_batch_size():
    with flagsaver.flagsaver(batch_size=0):
        assert get_batch_size(39) == 39 # 0 -> full batch
    with flagsaver.flagsaver(batch_size=13):
        assert get_batch_size(39) == 13
    with flagsaver.flagsaver(batch_size=10):
        with pytest.raises(ValueError, match="does not divide the training set size 39"):
            get_batch_size(39)

def test_save_train_test_ds_as_hdf5():
    ds = 'ds15_8Bin' if FLAGS.modes==1 else 'ds16_6modes'
    seed = 12345
    train_ds, val_ds, test_ds = load_datasets(ds, seed)
    filepath = f"saved_params/{ds}/train_test_{ds}_M{FLAGS.shots}_SEED{seed}.hdf5"
    try:
        save_train_test_ds_as_hdf5(ds, train_ds, val_ds, test_ds, seed)
        assert os.path.exists(filepath)
        save_train_test_ds_as_hdf5(ds, train_ds, val_ds, test_ds, seed) # must not overwrite or crash
        with h5py.File(filepath, "r") as f:
            assert set(f.keys()) == {'train_ds', 'val_ds', 'test_ds'}
            assert f['val_ds/labels'].shape[0] == len(val_ds['labels'])
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)

def test_initialize_model():
    opt, state, params, QuAttnNet = initialize_model()
    layer_dims = list(map(int, FLAGS.layer_dims))
    for idx, l in enumerate(layer_dims[:-1]):
        if idx==0:
            jnp.array(params['weights_decoder'][0]).shape == (l,FLAGS.num_encode_layers+1)
        else:
            assert jnp.array(params['weights_decoder'][idx]).shape == (l, layer_dims[idx-1])
            assert jnp.array(params['bias_decoder'][idx]).shape == (l,)

@pytest.mark.parametrize("regu, suppress_k",[
    (0.,0.),
    (0.1,0),
    (0.,0.1),
    (0.1,0.1)
    ])

def test_main_training_and_saving(regu, suppress_k):
    if FLAGS.modes ==1:
        current_dataset='ds15_8Bin'
    elif FLAGS.modes==6:
        current_dataset='ds16_6modes'
    train_ds, val_ds, test_ds= load_datasets(current_dataset)
    QuAttnNet = PreSymbolicRegressionNet(num_modes=FLAGS.modes, 
                                    num_layers=FLAGS.num_encode_layers,
                                   )
    params_model = QuAttnNet.init_params([14,4,1],rng,FLAGS.modes,FLAGS.num_encode_layers)['params']
    opt, state, params, QuAttnNet = initialize_model()
    res = main_training(rng,opt,state,params,QuAttnNet, 20, train_ds, test_ds,regu, suppress_k, val_ds=val_ds)
    new_params, state, cl, ncl = res['params'], res['state'], res['cl_accuracy'], res['ncl_accuracy']
    assert set(res['accuracy']) == set(res['loss']) == {'train','val','test'}
    assert all(len(v) == 4 for v in res['accuracy'].values()) # 20 epochs -> 4 recorded epochs
    assert list(res['recorded_epochs']) == [5, 10, 15, 20]
    #print(jax.tree_util.tree_map(lambda x,y: x.shape==y.shape, params, new_params))
    _=save_encoder_outputs_and_predictions(QuAttnNet, params_model, train_ds, current_dataset, regu, suppress_k,"/Testfile.hdf5", seed=3)
    filepath="PolynomialRegression/EncoderOutputsAndModelsPrediction/" \
        + current_dataset + f"/{FLAGS.num_encode_layers}el/{int(FLAGS.shots/1000)}kshots/"    
    
    assert os.path.exists(filepath+"Testfile.hdf5")
    with h5py.File(filepath+"Testfile.hdf5", "r") as f:
        assert f.attrs["SEED"] == 3
    os.remove(filepath+"Testfile.hdf5")
