"""wspedit: reusable weight-edit tools (pure numpy/torch; also copied into agent workspaces as wslib/wspedit).

  closed_form    ridge / least squares / random features            -- the solver behind every other tool
  affine_input   re-calibrate an input channel (bias, scale) by editing the input normaliser
  ridge_refit    refit one Linear layer to new targets, anchored to its old weights
  residual_block build a declarative extension block fitted in closed form (random features + ridge)
  virtual_obs    make the policy see a transformed observation (fold a linear map; targets for nonlinear maps)
  capacity       LoRA / adapter specs, parameter counting, cap checks
Each module's docstring says WHEN to use it.
"""
