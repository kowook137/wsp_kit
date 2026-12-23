"""KB template (p3-mlp-wrench-bias-retare, p3/b localisation offsets): remove a constant input bias via the normaliser.
Fill CHANNELS and BIAS from the logs (e.g. mean of the channel in free air), then use as a patch."""
import os, sys
sys.path.insert(0, os.path.join(os.getcwd(), "wslib"))
from wspedit.affine_input import remove_bias

CHANNELS = [26]          # e.g. wrench[2] in a 33-dim layout -- CHANGE
BIAS = [-8.0]            # raw units read too high by this amount -- CHANGE


def apply(sd):
    return remove_bias(sd, CHANNELS, BIAS)
