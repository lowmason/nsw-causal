"""Environment smoke tests (Task 1). Facts recorded here are for Task 6 (BART trimming).

bartz 0.15.0 conventions, checked in the installed source and by running it:
- Import path: `from bartz.BART import mc_gbart` (also exports `gbart`).
- `type='pbart'` fits a probit-link binary model.
- `x_train` is rows by features, shape (n, p), annotated `Real[ArrayLike, 'n p']`. This is
  not the R BART layout (p, n). The source transposes it inside.
- `y_train` is annotated `Float32[ArrayLike, ' n']`. A float32 array of 0/1 is the
  documented dtype. A run on the same data showed that bool, int64 and float64 are also
  accepted and give identical fits (cast to float32). Pass float32 to match the annotation.
- `fit.prob_train` has shape (ndpost, n). `fit.prob_train_mean` has shape (n,).
- `mc_cores=2` on a one-device CPU emits a UserWarning and falls back to 1 device.
  Set `printevery=None` to silence progress output.
- bartz refuses `jax_enable_x64` (decorator `forbid_x64`), so x64 stays off.
"""

import numpy as np
from scipy.stats import norm


def test_jax_x64_off():
  import jax

  assert not jax.config.jax_enable_x64


def test_jax_random_key():
  import jax

  k = jax.random.key(0)
  assert jax.random.normal(k, (3,)).shape == (3,)


def test_bartz_pbart_smoke():
  from bartz.BART import mc_gbart

  n, ndpost = 500, 200
  rng = np.random.default_rng(0)
  x = rng.normal(size=(n, 5)).astype(np.float32)
  p_true = norm.cdf(0.8 * x[:, 0] - 0.6 * x[:, 1] + 0.3 * x[:, 2] * x[:, 3])
  y = rng.binomial(1, p_true).astype(np.float32)
  fit = mc_gbart(x, y, type='pbart', ndpost=ndpost, nskip=200, mc_cores=2, seed=0, printevery=None)
  assert fit.prob_train.shape == (ndpost, n)
  assert np.corrcoef(np.asarray(fit.prob_train_mean), p_true)[0, 1] > 0.7
