# -*- coding: utf-8 -*-
"""Alias shim: mechanics subpackage re-export of the shared dual-shape helpers."""
from core.decision._duck import (  # noqa: F401
    _MISSING, _as_list, _call, _dict, _first, _float, _get, _has, _int, _int_tuple,
    _mapping, _opt_float, _opt_int, _str, _str_tuple, _strip,
)

__all__ = [
    "_MISSING", "_get", "_has", "_first", "_int", "_float", "_as_list", "_str", "_strip", "_dict",
    "_mapping", "_str_tuple", "_int_tuple", "_opt_int", "_opt_float", "_call",
]
