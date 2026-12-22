import os, sys
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from absl.testing import flagsaver

SCRIPTPATH = os.path.abspath(__file__)
REPODIR = os.path.split(os.path.split(SCRIPTPATH)[0])[0]
sys.path.append(REPODIR)

import train_DenseFF as T
from model_DenseFF import DenseFF

FLAGS = T.FLAGS
IN_DIM = 25
N = 24  # 12 classical + 12 nonclassical samples


# ----------------------------------------------------------------------------
# fixtures
# ----------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def restore_flags():
    """ every test may change FLAGS; they are put back afterwards """
    with flagsaver.flagsaver():
        yield

@pytest.fixture
def model():
    return DenseFF(features=(8, 4, 1))  # tuple: the module has to be hashable for jit


@pytest.fixture
def params(model):
    return model.init(jax.random.PRNGKey(0), jnp.ones((1, IN_DIM)))


@pytest.fixture
def ds():
    """ Synthetic, linearly separable histograms:
        classical samples have their weight in the low bins, nonclassical in the high bins. """
    rng = np.random.default_rng(0)
    cl = rng.random((N // 2, IN_DIM)) * np.linspace(1.0, 0.0, IN_DIM) ** 2
    ncl = rng.random((N // 2, IN_DIM)) * np.linspace(0.0, 1.0, IN_DIM) ** 2
    hist = np.concatenate((cl, ncl), axis=0)
    hist = hist / hist.sum(axis=1, keepdims=True)
    return {'hist': hist, 'labels': [0] * (N // 2) + [1] * (N // 2)}


def _set_last_bias(params, value):
    """ set the bias of the last Dense layer (Dense_2 for features=(8,4,1)) """
    return jax.tree_util.tree_map_with_path(
        lambda path, a: jnp.full_like(a, value) if "Dense_2" in str(path) and "bias" in str(path) else a,
        params)


# ----------------------------------------------------------------------------
# data handling
# ----------------------------------------------------------------------------
def test_get_h5py_ds(tmp_path):
    cl, ncl = np.random.rand(5, IN_DIM), np.random.rand(3, IN_DIM)
    np.savez(tmp_path / "ds.npz", cl_hist=cl, ncl_hist=ncl)
    out = T.get_h5py_ds(str(tmp_path / "ds.npz"))
    assert out['hist'].shape == (8, IN_DIM)
    assert out['labels'] == [0] * 5 + [1] * 3
    np.testing.assert_array_equal(out['hist'][:5], cl)
    np.testing.assert_array_equal(out['hist'][5:], ncl)


def test_train_val_test_split(ds):
    tr, va, te = T.get_train_val_test_set(ds, jax.random.PRNGKey(1), 0.5, 0.25)
    assert (len(tr['hist']), len(va['hist']), len(te['hist'])) == (12, 6, 6)
    for part in (tr, va, te):
        assert len(part['hist']) == len(part['labels'])
    # disjoint and complete: every histogram row appears exactly once
    rows = [tuple(np.round(h, 12)) for part in (tr, va, te) for h in part['hist']]
    assert len(set(rows)) == N
    # labels stay attached to their histograms
    for part in (tr, va, te):
        for h, l in zip(part['hist'], part['labels']):
            idx = np.where(np.all(np.isclose(ds['hist'], h), axis=1))[0][0]
            assert ds['labels'][idx] == l


def test_train_val_test_split_is_seeded(ds):
    a = T.get_train_val_test_set(ds, jax.random.PRNGKey(3))[0]
    b = T.get_train_val_test_set(ds, jax.random.PRNGKey(3))[0]
    c = T.get_train_val_test_set(ds, jax.random.PRNGKey(4))[0]
    np.testing.assert_array_equal(np.array(a['hist']), np.array(b['hist']))
    assert not np.array_equal(np.array(a['hist']), np.array(c['hist']))


@pytest.mark.parametrize("tr,va", [(0.0, 0.2), (0.8, 0.2), (0.9, 0.2), (0.5, -0.1)])
def test_train_val_test_split_invalid_ratios(ds, tr, va):
    with pytest.raises(ValueError):
        T.get_train_val_test_set(ds, jax.random.PRNGKey(0), tr, va)


def test_get_batch_size():
    FLAGS.batch_size = 0
    assert T.get_batch_size(24) == 24            # full batch
    FLAGS.batch_size = 6
    assert T.get_batch_size(24) == 6
    FLAGS.batch_size = 5
    with pytest.raises(ValueError, match="does not divide"):
        T.get_batch_size(24)


# ----------------------------------------------------------------------------
# optimizer
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("plateau", [False, True])
def test_create_train_state(model, params, plateau):
    FLAGS.reduce_on_plateau = plateau
    opt, state = T.create_train_state(model, params, learning_rate=1e-2)
    assert hasattr(opt, 'update') and hasattr(opt, 'init')
    # optimizer state has to mirror the parameter tree (adam: mu and nu)
    n_param_leaves = len(jax.tree_util.tree_leaves(params))
    assert len(jax.tree_util.tree_leaves(state)) >= 2 * n_param_leaves


# ----------------------------------------------------------------------------
# loss
# ----------------------------------------------------------------------------
def test_loss_fn_matches_manual_bce(model, params, ds):
    idx = [0, 1, 13, 14]
    x = jnp.array(ds['hist'])[jnp.array(idx)]
    y = jnp.array(ds['labels'])[jnp.array(idx)].reshape(-1, 1)
    loss, logits = T.loss_fn(params, x, y, model.apply, 0.0, 0.0)
    p = model.apply(params, x)
    expected = -jnp.mean(y * jnp.log(p) + (1 - y) * jnp.log(1 - p))
    assert logits.shape == (4, 1)
    np.testing.assert_allclose(logits, p, rtol=1e-6)
    np.testing.assert_allclose(loss, expected, rtol=1e-5)


def test_loss_fn_regularization_only_penalizes_label_0(model, params, ds):
    x = jnp.array(ds['hist'])[jnp.array([0, 1, 13, 14])]
    y = jnp.array([[0], [0], [1], [1]])
    r = 0.3
    l0, p = T.loss_fn(params, x, y, model.apply, 0.0, 0.0)
    lr, _ = T.loss_fn(params, x, y, model.apply, r, 0.0)
    np.testing.assert_allclose(lr - l0, r * jnp.sum((1 - y) * p ** 2), rtol=1e-5)


def test_loss_fn_label_shape_matters(model, params, ds):
    """ (N,) labels against (N,1) predictions silently broadcast to (N,N); the loss then
        no longer is the per-sample cross entropy. Guards the reshape in get_prediction_distribution. """
    x = jnp.array(ds['hist'])
    y = jnp.array(ds['labels'])
    good, _ = T.loss_fn(params, x, y.reshape(-1, 1), model.apply, 0.0, 0.0)
    bad, _ = T.loss_fn(params, x, y, model.apply, 0.0, 0.0)
    assert not np.isclose(good, bad)


@pytest.mark.parametrize("label,expected", [(1, 0.0), (0, -np.log(1e-6))])
def test_loss_fn_saturated_output_is_finite(model, params, label, expected):
    sat = _set_last_bias(params, 100.0)   # sigmoid -> 1.0 in float32
    x = jnp.ones((IN_DIM,)) / IN_DIM
    y = jnp.array([label])
    loss, logits = T.loss_fn(sat, x, y, model.apply, 0.0, 0.0)
    assert np.isfinite(loss)
    np.testing.assert_allclose(loss, expected, rtol=1e-2, atol=1e-4)  # float32: 1-1e-6 is not exact
    grads = jax.grad(lambda p: T.loss_fn(p, x, y, model.apply, 0.0, 0.0)[0])(sat)
    assert all(np.all(np.isfinite(g)) for g in jax.tree_util.tree_leaves(grads))


# ----------------------------------------------------------------------------
# gradients / accuracy
# ----------------------------------------------------------------------------
def test_apply_model_single_sample(model, params, ds):
    x, y = jnp.array(ds['hist'][3]), jnp.array([ds['labels'][3]])
    grads, loss, acc, logits = T.apply_model(params, x, y, model, 0.0, 0.0)

    assert jax.tree_util.tree_structure(grads) == jax.tree_util.tree_structure(params)
    for g, p in zip(jax.tree_util.tree_leaves(grads), jax.tree_util.tree_leaves(params)):
        assert g.shape == p.shape and np.all(np.isfinite(g))
    assert logits.shape == (1,) and acc.shape == (1,) and acc.dtype == bool
    np.testing.assert_array_equal(acc, jnp.abs(logits - y) < 0.5)

    ref = jax.grad(lambda p: T.loss_fn(p, x, y, model.apply, 0.0, 0.0)[0])(params)
    for g, r in zip(jax.tree_util.tree_leaves(grads), jax.tree_util.tree_leaves(ref)):
        np.testing.assert_allclose(g, r, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("reg", [0.0, 0.1])
def test_vmapped_mean_gradient_equals_full_batch_gradient(model, params, ds, reg):
    """ This is the way the gradients are used in train_test_epoch. """
    x = jnp.array(ds['hist'])[:6]
    y = jnp.array(ds['labels'])[:6].reshape(6, 1)
    v_apply = jax.vmap(T.apply_model, in_axes=(None, 0, 0, None, None, None))
    grads, loss, acc, _ = v_apply(params, x, y, model, reg, 0.0)
    mean_grads = jax.tree.map(lambda g: jnp.mean(g, axis=0), grads)

    # loss_fn averages the cross entropy but sums the regularization over samples, so compare
    # against the mean of per-sample losses
    ref = jax.grad(lambda p: jnp.mean(jax.vmap(
        lambda xi, yi: T.loss_fn(p, xi, yi, model.apply, reg, 0.0)[0])(x, y)))(params)
    for g, r in zip(jax.tree_util.tree_leaves(mean_grads), jax.tree_util.tree_leaves(ref)):
        np.testing.assert_allclose(g, r, rtol=1e-4, atol=1e-7)
    assert loss.shape == (6,) and acc.shape == (6, 1)


# ----------------------------------------------------------------------------
# parameter update
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("plateau", [False, True])
def test_update_model_changes_params_and_decreases_loss(model, params, ds, plateau):
    FLAGS.reduce_on_plateau = plateau
    opt, state = T.create_train_state(model, params, learning_rate=1e-2)
    x = jnp.array(ds['hist'])
    y = jnp.array(ds['labels']).reshape(-1, 1)
    loss_before, _ = T.loss_fn(params, x, y, model.apply, 0.0, 0.0)

    grads = jax.grad(lambda p: T.loss_fn(p, x, y, model.apply, 0.0, 0.0)[0])(params)
    new_params, new_state = T.update_model(params, opt, state, grads, jnp.array(0.5))

    assert jax.tree_util.tree_structure(new_params) == jax.tree_util.tree_structure(params)
    changed = [not np.allclose(a, b) for a, b in zip(jax.tree_util.tree_leaves(new_params),
                                                     jax.tree_util.tree_leaves(params))]
    assert any(changed)
    loss_after, _ = T.loss_fn(new_params, x, y, model.apply, 0.0, 0.0)
    assert loss_after < loss_before


# ----------------------------------------------------------------------------
# epochs
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("batch_size", [0, 6])
def test_train_epoch_runs_and_learns(model, params, ds, batch_size):
    FLAGS.batch_size = batch_size
    FLAGS.reduce_on_plateau = False
    opt, state = T.create_train_state(model, params, learning_rate=1e-2)
    rng = jax.random.PRNGKey(0)

    losses = []
    for epoch in range(150):
        rng, key = jax.random.split(rng)
        state, params, loss, acc = T.train_test_epoch(opt, state, model, params, ds, key,
                                                      'train', 0.0, 0.0)
        losses.append(float(loss))
    assert all(np.isfinite(losses))
    assert losses[-1] < 0.8 * losses[0]
    assert 0.0 <= acc <= 1.0
    assert acc > 0.8   # the synthetic data is separable


def test_train_epoch_with_nondividing_batch_size_raises(model, params, ds):
    FLAGS.batch_size = 5
    opt, state = T.create_train_state(model, params, learning_rate=1e-2)
    with pytest.raises(ValueError):
        T.train_test_epoch(opt, state, model, params, ds, jax.random.PRNGKey(0), 'train', 0.0, 0.0)


@pytest.mark.parametrize("phase", ["test", "val"])
def test_eval_epoch_does_not_change_params(model, params, ds, phase):
    opt, state = T.create_train_state(model, params, learning_rate=1e-2)
    before = jax.tree.map(lambda a: np.array(a), params)
    loss, acc = T.train_test_epoch(opt, state, model, params, ds, jax.random.PRNGKey(0),
                                   phase, 0.0, 0.0)
    assert np.isfinite(loss) and 0.0 <= acc <= 1.0
    for a, b in zip(jax.tree_util.tree_leaves(before), jax.tree_util.tree_leaves(params)):
        np.testing.assert_array_equal(a, b)


def test_eval_loss_matches_mean_of_sample_losses(model, params, ds):
    opt, state = T.create_train_state(model, params, learning_rate=1e-2)
    loss, acc = T.train_test_epoch(opt, state, model, params, ds, jax.random.PRNGKey(0),
                                   'test', 0.0, 0.0)
    x = jnp.array(ds['hist'])
    y = jnp.array(ds['labels']).reshape(-1, 1)
    p = model.apply(params, x)
    ref_loss = -jnp.mean(y * jnp.log(p) + (1 - y) * jnp.log(1 - p))
    ref_acc = jnp.mean(jnp.abs(p - y) < 0.5)
    np.testing.assert_allclose(loss, ref_loss, rtol=1e-4)
    np.testing.assert_allclose(acc, ref_acc, rtol=1e-6)


# ----------------------------------------------------------------------------
# predictions
# ----------------------------------------------------------------------------
def test_get_prediction_distribution(model, params, ds):
    cl, ncl = T.get_prediction_distribution(model, params, ds, 0.0, 0.0)
    assert cl.shape == (N // 2,) and ncl.shape == (N // 2,)
    assert np.all((cl > 0) & (cl < 1)) and np.all((ncl > 0) & (ncl < 1))

    p = np.array(model.apply(params, jnp.array(ds['hist']))).reshape(-1)
    labels = np.array(ds['labels'])
    np.testing.assert_allclose(cl, p[labels == 0], rtol=1e-5)
    np.testing.assert_allclose(ncl, p[labels == 1], rtol=1e-5)
