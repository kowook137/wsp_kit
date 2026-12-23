"""Image + state ODE policy (see plugins/img/common.py)."""
from ...core.adapter import register
from ..img.common import ImgAdapter


@register("img_ode")
class ImgODEAdapter(ImgAdapter):
    base_kind = "ode"
