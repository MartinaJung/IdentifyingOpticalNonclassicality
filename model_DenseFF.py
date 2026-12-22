import jax, functools
import jax.numpy as jnp
import numpy as np
from jax import random, vmap
from flax import linen as nn
from flax.typing import Initializer
from flax.linen.module import Module
from jax.tree_util import tree_structure

key = jax.random.PRNGKey(seed=0)


class DenseFF(nn.Module):
    
    features : tuple[int, ...] # order of highest correlation

    @nn.compact
    def __call__(self, x):
        for f in self.features[:-1]:
            x = nn.relu(nn.Dense(f)(x))
        return nn.sigmoid(nn.Dense(self.features[-1])(x))