import jax, os, sys
import jax.numpy as jnp
import numpy as np
import pytest

SCRIPTPATH = os.path.abspath(__file__)
REPODIR = os.path.split(os.path.split(SCRIPTPATH)[0])[0]
sys.path.append(REPODIR)

from model_DenseFF import DenseFF

IN_DIM = 25
BATCH = 7


@pytest.mark.parametrize("features", [[4], [16, 1], [32, 16, 8, 3]])
def test_param_shapes_match_features(features):
    model = DenseFF(features=features)
    x = jnp.ones((BATCH, IN_DIM))
    params = model.init(jax.random.PRNGKey(0), x)["params"]

    # one Dense layer per entry in features
    assert len(params) == len(features)

    in_dims = [IN_DIM] + features[:-1]
    for i, (n_in, n_out) in enumerate(zip(in_dims, features)):
        layer = params[f"Dense_{i}"]
        assert layer["kernel"].shape == (n_in, n_out)
        assert layer["bias"].shape == (n_out,)


@pytest.mark.parametrize("features", [[4], [16, 1], [32, 16, 8, 3]])
def test_output_shape(features):
    model = DenseFF(features=features)
    x = jnp.ones((BATCH, IN_DIM))
    params = model.init(jax.random.PRNGKey(0), x)
    y = model.apply(params, x)
    assert y.shape == (BATCH, features[-1])


def test_init_values():
    features = [256, 128, 1]
    model = DenseFF(features=features)
    x = jnp.ones((BATCH, IN_DIM))
    params = model.init(jax.random.PRNGKey(0), x)["params"]

    in_dims = [IN_DIM] + features[:-1]
    for i, n_in in enumerate(in_dims):
        k = np.asarray(params[f"Dense_{i}"]["kernel"])
        b = np.asarray(params[f"Dense_{i}"]["bias"])
        # biases start at zero
        assert np.all(b == 0)
        # lecun_normal: mean ~ 0, std ~ sqrt(1 / fan_in) (truncated normal, so loose tolerance)
        assert abs(k.mean()) < 0.05 * np.sqrt(1 / n_in) * 3
        np.testing.assert_allclose(k.std(), np.sqrt(1 / n_in), rtol=0.1)
        assert np.all(np.isfinite(k))


def test_init_is_deterministic_and_key_dependent():
    model = DenseFF(features=[16, 4])
    x = jnp.ones((BATCH, IN_DIM))
    p1 = model.init(jax.random.PRNGKey(0), x)
    p2 = model.init(jax.random.PRNGKey(0), x)
    p3 = model.init(jax.random.PRNGKey(1), x)

    same = jax.tree_util.tree_map(lambda a, b: np.array_equal(a, b), p1, p2)
    assert all(jax.tree_util.tree_leaves(same))
    assert not np.array_equal(p1["params"]["Dense_0"]["kernel"],
                              p3["params"]["Dense_0"]["kernel"])


def test_output_in_unit_interval():
    model = DenseFF(features=[16, 3])
    x = jax.random.normal(jax.random.PRNGKey(1), (BATCH, IN_DIM)) * 10  # large inputs
    params = model.init(jax.random.PRNGKey(0), x)
    y = np.asarray(model.apply(params, x))
    assert np.all(y >= 0) and np.all(y <= 1)
    assert np.all(np.isfinite(y))


def test_zero_input_gives_half_and_last_layer_is_sigmoid_not_relu():
    # zero input + zero biases -> pre-activation 0 -> sigmoid(0) = 0.5
    model = DenseFF(features=[8, 2])
    x = jnp.zeros((BATCH, IN_DIM))
    params = model.init(jax.random.PRNGKey(0), x)
    np.testing.assert_allclose(model.apply(params, x), 0.5, atol=1e-6)

    # a very negative last bias must push the output towards 0 but not below it
    # (a ReLU would give exactly 0; a sigmoid gives a small positive value)
    params = jax.tree_util.tree_map_with_path(
        lambda path, a: jnp.full_like(a, -10.0)
        if "Dense_1" in str(path) and "bias" in str(path) else a,
        params,
    )
    y = np.asarray(model.apply(params, x))
    assert np.all(y > 0) and np.all(y < 1e-3)


def test_works_under_vmap():
    model = DenseFF(features=[16, 3])
    x = jnp.ones((5, BATCH, IN_DIM))
    params = model.init(jax.random.PRNGKey(0), x[0])
    y = jax.vmap(lambda xi: model.apply(params, xi))(x)
    assert y.shape == (5, BATCH, 3)