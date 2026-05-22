# JAX_CFD_CAVITYFLOW
CFD Research done in Spring '26 semester under Prof. Alec Linot

This repo explores finite-difference simulation of 2D lid-driven cavity flow using JAX, including validation against a NumPy baseline and gradient-based optimization of the lid velocity schedule.

## File Structure

```
JAX_CFD_CAVITYFLOW/
├── LICENSE
├── README.md
├── .gitignore
├── requirements.txt
└── cavityFlow/
    ├── cavity_flow_jax.ipynb
    ├── validation_numpy_vs_jax.ipynb
    ├── 2D_lid_warmstart_lbfgs.ipynb
    └── 2D_lid_warmstart_lbfgs_fourier_velocity.ipynb
```

## Notebooks

**`cavity_flow_jax.ipynb`**  
A direct port of the NumPy lid-driven cavity solver to JAX (`jnp`). It Implements the pressure Poisson equation and NS time-stepping. Serves as the baseline for all subsequent work using JAX and Scipy Optimizers.

**`validation_numpy_vs_jax.ipynb`**  
Cross-validates the JAX and NumPy solvers by executing both notebooks programmatically, computing L2 norm errors for `u`, `v`, and `p`. This notebook was specifically created to verify the jax port produced the exact same flow fields as the numpy implementation. The link for the numpy implementation can be found below for accreditation:

https://www.devitoproject.org/examples/cfd/07_cavity_flow.html


**`2D_lid_warmstart_lbfgs.ipynb`**  
Two-phase optimization of the lid velocity schedule. Phase 1 warm-starts the flow from rest using a sin wave lid velocity profile to develop a physical recirculation field. Phase 2 uses SciPy L-BFGS-B optimzer along with  JAX gradients to find the optimal time-varying schedule `a*(t)` that minimizes spacial-averaged drag `|du/dy|`. The control variable is the raw lid velocity directly proportional to the number of timesteps (shape `(nt,)`).

**`2D_lid_warmstart_lbfgs_fourier_velocity.ipynb`**  
Same warm-start L-BFGS-B setup as above, but the lid schedule is reparametrized in the Fourier domain: the optimizer searches over `N=20` (can be altered in the config cell) sine-wave amplitudes rather than per-timestep values like the previous implementation. This is our most recent work that will benefit from further continuation.

## Dependencies used in notebooks

- `jax`, `jaxlib`
- `numpy`
- `scipy`
- `matplotlib`