import jax
import numpyro
import jax.numpy as jnp
from numpyro.infer import Predictive, SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal
import numpyro.distributions as dist

def m():
    a = numpyro.sample('a', dist.Normal(0,1))
    numpyro.deterministic('b', a * 2)
    return a

g = AutoNormal(m)
svi = SVI(m, g, numpyro.optim.Adam(0.1), Trace_ELBO())
state = svi.init(jax.random.PRNGKey(0))
params = svi.get_params(state)

p = Predictive(m, guide=g, params=params, num_samples=2, return_sites=['a', 'b'])
samples = p(jax.random.PRNGKey(1))
print("Samples keys:", samples.keys())
print("Samples a:", samples['a'])
