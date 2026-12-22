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

from main_AlCla import *
from polynom_skelleton import number_thetas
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
    suffix = '' if FLAGS.reduce_on_plateau else '_no_scheduler'
    filepath = f"saved_params/{ds}/train_test_{ds}_M{FLAGS.shots}_SEED{seed}{suffix}.hdf5"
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
    opt, state, params, permu, QuAttnNet = initialize_model()
    assert len(jnp.array(params['theta']))+1==number_thetas(1,FLAGS.num_encode_layers+1)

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
    opt, state, params, permu, QuAttnNet = initialize_model()
    res = main_training(rng,opt,state,params,QuAttnNet, 20, train_ds, test_ds,regu, suppress_k, val_ds=val_ds)
    new_params, state, cl, ncl = res['params'], res['state'], res['cl_accuracy'], res['ncl_accuracy']
    assert set(res['accuracy']) == set(res['loss']) == {'train','val','test'}
    assert all(len(v) == 4 for v in res['accuracy'].values()) # 20 epochs -> 4 recorded epochs
    assert list(res['recorded_epochs']) == [5, 10, 15, 20]
    #print(jax.tree_util.tree_map(lambda x,y: x.shape==y.shape, params, new_params))
    for key in params:
        assert jax.tree_util.tree_map(lambda x,y: x.shape==y.shape, params, new_params)[key]
    seed = 3
    save_predictions(new_params,permu,cl, ncl, current_dataset, regu, suppress_k, "Testfile.hdf5", seed=seed,
                     train_size=len(train_ds['labels']))
    # Check that there is a file
    filepath=f"saved_params/{current_dataset}/{FLAGS.num_encode_layers}el/{int(FLAGS.shots/1000)}kshots/Seed{seed}_for_traintest/"
    assert os.path.exists(filepath+"Testfile.hdf5")
    with h5py.File(filepath+"Testfile.hdf5", "r") as f:
        assert f.attrs["SEED"] == seed
    os.remove(filepath+"Testfile.hdf5")
    try:
        os.rmdir(filepath)
    except OSError:
        pass # directory not empty