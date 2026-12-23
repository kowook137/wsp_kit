"""Image + state ACT policy (see plugins/img/common.py)."""
from ...core.adapter import register
from ..img.common import ImgAdapter


@register("img_act")
class ImgACTAdapter(ImgAdapter):
    base_kind = "act"
