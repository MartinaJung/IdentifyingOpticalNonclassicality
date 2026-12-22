import os, sys
import matplotlib
matplotlib.use("Agg")
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from absl.testing import flagsaver

SCRIPTPATH = os.path.abspath(__file__)
REPODIR = os.path.split(os.path.split(SCRIPTPATH)[0])[0]
sys.path.append(REPODIR)

import main_DenseFF as M
from model_DenseFF import DenseFF

FLAGS = M.FLAGS
IN_DIM = 25
DS = "dsTest"


# ----------------------------------------------------------------------------
# fixtures
# ----------------------------------------------------------------------------
@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """ Run in an empty temporary directory containing a small synthetic dataset, so that
        nothing is read from / written to the real datasets/ and saved_params/ folders. """
    rng = np.random.default_rng(0)
    n = 50  # per class
    cl = rng.random((n, IN_DIM)) * np.linspace(1.0, 0.0, IN_DIM) ** 2
    ncl = rng.random((n, IN_DIM)) * np.linspace(0.0, 1.0, IN_DIM) ** 2
    cl, ncl = (h / h.sum(axis=1, keepdims=True) for h in (cl, ncl))
    d = tmp_path / "datasets" / DS
    d.mkdir(parents=True)
    np.savez(d / f"{DS}_histogram_{int(FLAGS.shots / 1000)}kshots.npz", cl_hist=cl, ncl_hist=ncl)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.fixture
def splits(workdir):
    return M.load_datasets(DS, seed=0)


# ----------------------------------------------------------------------------
# load_datasets
# ----------------------------------------------------------------------------
def test_load_datasets_split_sizes(splits):
    train, val, test = splits
    assert (len(train['labels']), len(val['labels']), len(test['labels'])) == (60, 20, 20)
    for part in splits:
        assert jnp.array(part['hist']).shape[1] == IN_DIM
        assert set(part['labels']) <= {0, 1}
    # both classes are present in every split
    assert all(set(part['labels']) == {0, 1} for part in splits)


def test_load_datasets_seed(workdir):
    a = M.load_datasets(DS, seed=1)[0]
    b = M.load_datasets(DS, seed=1)[0]
    c = M.load_datasets(DS, seed=2)[0]
    np.testing.assert_array_equal(np.array(a['hist']), np.array(b['hist']))
    assert not np.array_equal(np.array(a['hist']), np.array(c['hist']))


def test_load_datasets_wrong_histogram_length(workdir):
    d = workdir / "datasets" / "dsBad"
    d.mkdir()
    np.savez(d / f"dsBad_histogram_{int(FLAGS.shots / 1000)}kshots.npz",
             cl_hist=np.random.rand(10, 20), ncl_hist=np.random.rand(10, 20))
    with pytest.raises(Exception, match="histogram"):
        M.load_datasets("dsBad")


# ----------------------------------------------------------------------------
# initialize_model
# ----------------------------------------------------------------------------
def test_initialize_model_shapes_and_hashable():
    with flagsaver.flagsaver(layer_dims=[8, 4, 1]):
        opt, state, params, model = M.initialize_model()
    assert isinstance(model, DenseFF)
    hash(model)  # required for the static_argnames of the jitted functions
    assert tuple(model.features) == (8, 4, 1)
    shapes = {k: (v['kernel'].shape, v['bias'].shape) for k, v in params['params'].items()}
    assert shapes == {'Dense_0': ((25, 8), (8,)),
                      'Dense_1': ((8, 4), (4,)),
                      'Dense_2': ((4, 1), (1,))}
    assert model.apply(params, jnp.ones((3, IN_DIM))).shape == (3, 1)


def test_initialize_model_is_deterministic():
    p1 = M.initialize_model()[2]
    p2 = M.initialize_model()[2]
    for a, b in zip(jax.tree_util.tree_leaves(p1), jax.tree_util.tree_leaves(p2)):
        np.testing.assert_array_equal(a, b)


# ----------------------------------------------------------------------------
# save_train_test_ds_as_hdf5
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("plateau,tag", [(False, "_no_scheduler"), (True, "")])
def test_save_train_test_ds_as_hdf5(splits, plateau, tag):
    train, val, test = splits
    with flagsaver.flagsaver(reduce_on_plateau=plateau):
        M.save_train_test_ds_as_hdf5(DS, train, val, test, seed=7)
    fname = f"saved_params/{DS}/hist_train_test_{DS}_M{FLAGS.shots}_SEED7{tag}.hdf5"
    assert os.path.exists(fname)
    with h5py.File(fname, "r") as f:
        for name, part in (('train_ds', train), ('val_ds', val), ('test_ds', test)):
            np.testing.assert_allclose(f[f"{name}/images"][:], np.array(part['hist']))
            np.testing.assert_array_equal(f[f"{name}/labels"][:], np.array(part['labels']))


def test_save_train_test_ds_does_not_overwrite(splits, capsys):
    train, val, test = splits
    M.save_train_test_ds_as_hdf5(DS, train, val, test, seed=3)
    fname = f"saved_params/{DS}/hist_train_test_{DS}_M{FLAGS.shots}_SEED3_no_scheduler.hdf5"
    mtime = os.path.getmtime(fname)
    other = {'hist': np.zeros((2, IN_DIM)), 'labels': [0, 1]}
    M.save_train_test_ds_as_hdf5(DS, other, other, other, seed=3)
    assert os.path.getmtime(fname) == mtime
    with h5py.File(fname, "r") as f:
        assert f["train_ds/images"].shape == (60, IN_DIM)
    assert "already exist" in capsys.readouterr().out


# ----------------------------------------------------------------------------
# main_training
# ----------------------------------------------------------------------------
def _run(splits, epochs, **flags):
    train, val, test = splits
    flags = {'layer_dims': [8, 4, 1], 'batch_size': 0, **flags}
    with flagsaver.flagsaver(**flags):
        opt, state, params, model = M.initialize_model()
        res = M.main_training(jax.random.PRNGKey(0), opt, state, params, model, epochs,
                              train, test, 0.0, 0.0, val_ds=val)
    return res, params


def test_main_training_output_structure(splits):
    res, init_params = _run(splits, 10)
    assert set(res) >= {'params', 'best_epoch', 'state', 'best_idx', 'accuracy', 'loss',
                        'cl_accuracy', 'ncl_accuracy', 'lr_scale', 'recorded_epochs'}
    np.testing.assert_array_equal(res['recorded_epochs'], [5, 10])  # every 5th epoch
    for k in ('train', 'val', 'test'):
        assert res['loss'][k].shape == (2,) and res['accuracy'][k].shape == (2,)
        assert np.all(np.isfinite(res['loss'][k]))
        assert np.all((res['accuracy'][k] >= 0) & (res['accuracy'][k] <= 1))
    assert res['cl_accuracy'].shape == (2,) and res['ncl_accuracy'].shape == (2,)
    assert np.all((res['cl_accuracy'] >= 0) & (res['cl_accuracy'] <= 1))
    assert np.all((res['ncl_accuracy'] >= 0) & (res['ncl_accuracy'] <= 1))
    assert len(res['lr_scale']) == 2
    assert jax.tree_util.tree_structure(res['params']) == jax.tree_util.tree_structure(init_params)


def test_main_training_learns(splits):
    res, _ = _run(splits, 100)
    assert res['loss']['train'][-1] < 0.8 * res['loss']['train'][0]
    assert res['accuracy']['test'][-1] > 0.8  # synthetic data is separable
    assert res['cl_accuracy'][-1] > 0.8 and res['ncl_accuracy'][-1] > 0.8


def test_main_training_best_epoch_is_min_validation_loss(splits):
    res, init_params = _run(splits, 50, reduce_on_plateau=False)
    val = np.array(res['loss']['val'])
    assert res['best_idx'] == int(np.argmin(val))
    assert res['best_epoch'] == int(res['recorded_epochs'][res['best_idx']])
    assert res['best_epoch'] % 5 == 0
    # the returned parameters are those of the best epoch, not the final ones, unless they coincide
    train, val_ds, test = splits
    with flagsaver.flagsaver(layer_dims=[8, 4, 1], batch_size=0):
        _, _, _, model = M.initialize_model()
        loss, _ = M.train_test_epoch(None, None, model, res['params'], val_ds,
                                     jax.random.PRNGKey(0), 'val', 0.0, 0.0)
    np.testing.assert_allclose(loss, val.min(), rtol=1e-4)


def test_main_training_with_plateau_scheduler_returns_final_params(splits):
    res, _ = _run(splits, 10, reduce_on_plateau=True)
    assert res['best_epoch'] is None and res['best_idx'] == -1


def test_main_training_without_validation_set(splits):
    train, _, test = splits
    with flagsaver.flagsaver(layer_dims=[8, 4, 1], batch_size=0):
        opt, state, params, model = M.initialize_model()
        res = M.main_training(jax.random.PRNGKey(0), opt, state, params, model, 5,
                              train, test, 0.0, 0.0)  # val_ds=None
    assert set(res['loss']) == {'train', 'test'}
    assert res['best_idx'] == -1


def test_main_training_minibatches(splits):
    res, _ = _run(splits, 5, batch_size=20)
    assert np.all(np.isfinite(res['loss']['train']))


# ----------------------------------------------------------------------------
# save_predictions
# ----------------------------------------------------------------------------
def test_save_predictions_writes_file_with_attrs(splits):
    res, _ = _run(splits, 5)
    M.save_predictions(res['params'], 0.9, 0.8, DS, 0.1, 0.0,
                       seed=2, train_size=60, best_epoch=5)
    folder = f"saved_params/{DS}/{FLAGS.num_encode_layers}el/{int(FLAGS.shots / 1000)}kshots/DenseFF/Seed2_for_traintest"
    files = os.listdir(folder)
    assert len(files) == 1
    with h5py.File(os.path.join(folder, files[0]), "r") as f:
        assert float(f["cl_accuracy"][()]) == 0.9
        assert float(f["ncl_accuracy"][()]) == 0.8
        assert int(f["best_epoch"][()]) == 5
        assert f.attrs["REGULARIZATION"] == 0.1 and f.attrs["SEED"] == 2


def test_save_predictions_stores_kernels_and_biases(splits):
    res, _ = _run(splits, 5)
    M.save_predictions(res['params'], 0.9, 0.8, DS, 0.1, 0.0,
                       seed=5, train_size=60, best_epoch=5)
    folder = f"saved_params/{DS}/{FLAGS.num_encode_layers}el/{int(FLAGS.shots / 1000)}kshots/DenseFF/Seed5_for_traintest"
    with h5py.File(os.path.join(folder, os.listdir(folder)[0]), "r") as f:
        for layer, leaves in res['params']['params'].items():
            for name, value in leaves.items():
                np.testing.assert_array_equal(f[f"params/{layer}/{name}"][:], np.asarray(value))
