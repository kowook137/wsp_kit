"""Input re-calibration through the normaliser: x_norm = x * scale + offset.

WHEN: a sensor channel has a constant bias (bad tare, mount preload) or a gain error, or a localisation estimate
has a constant offset -- i.e. the RAW input differs from what the policy saw in training by an affine map
x_train = a * x_new + c on some channels. Estimate a, c from the logs (e.g. free-air force samples, drop positions).
The edit is exact for linear input paths. Side effect: it is fault specific -- if the fault goes away, the edit is a
fault of its own. If a fixed nonlinear transform precedes the normaliser, fit the affine re-map of the TRANSFORMED
channel by least squares instead (closed_form.ridge).
Keys: ODE policies "normalizer.params_dict.agent_pos.scale/offset"; MLP (P3) "in_mean"/"in_std" (x_norm = (x-mean)/std).
"""
import torch


def remap(sd, idx, a=1.0, c=0.0, scale_key="normalizer.params_dict.agent_pos.scale", offset_key="normalizer.params_dict.agent_pos.offset"):
    """Make the policy treat raw x on channels idx as a * x + c. Returns a new sd."""
    sd = dict(sd); s, o = sd[scale_key].clone(), sd[offset_key].clone()
    idx = torch.as_tensor(idx); a = torch.as_tensor(a, dtype=s.dtype); c = torch.as_tensor(c, dtype=s.dtype)
    o[idx] = o[idx] + s[idx] * c; s[idx] = s[idx] * a
    sd[scale_key], sd[offset_key] = s, o
    return sd


def remove_bias(sd, idx, bias, **keys):
    """Raw channel reads `bias` too high: x_train = x - bias."""
    return remap(sd, idx, 1.0, -torch.as_tensor(bias, dtype=torch.float64), **keys)


def remove_bias_meanstd(sd, idx, bias, mean_key="in_mean"):
    """Same for (x - mean) / std normalisers."""
    sd = dict(sd); m = sd[mean_key].clone(); m[torch.as_tensor(idx)] += torch.as_tensor(bias, dtype=m.dtype); sd[mean_key] = m
    return sd
