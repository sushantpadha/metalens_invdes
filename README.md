# metalens inverse design

Implemented a PINN (based on UNet architecture) based surrogate solver for Maxwell's equations, which is used for gradient-based optimization over metalens geometries to produce desired results through inverse design.

Code and (most) ideas are based on this paper: https://arxiv.org/abs/2212.10703

Some changes include:
- Custom implementation of Yee discretization and PML layers for creating curl operator matrices. Achieved using scipy and torch's sparse matrix tools. The authors used the `angler` package.
- Used torch lightning for setting up the training environment (MAY CHANGE LATER)
- ...
