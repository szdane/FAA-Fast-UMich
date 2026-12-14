"""Let code written for OpenAP 2.2-2.4 also run on OpenAP 2.5 and later.

OpenAP 2.5.0 changed three things this project relies on:

1. the module ``openap.extra.aero`` became ``openap.aero``;
2. on the CasADi side, ``oc.aero.distance``, ``bearing`` and ``latlon`` moved to ``oc.geo``;
3. ``openap.aero.distance`` and ``bearing`` stopped accepting plain Python lists.

``patch_openap()`` restores the old names and the list handling. It changes nothing on
OpenAP 2.4 and earlier. Call it before importing the project modules that use OpenAP.
"""
import functools
import importlib
import sys
from importlib.metadata import PackageNotFoundError, version

import numpy as np

MOVED_TO_GEO = ("distance", "bearing", "latlon")
LIST_FUNCTIONS = ("distance", "bearing")


def _accepting_lists(function):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        args = [np.asarray(arg, dtype=float) if isinstance(arg, (list, tuple)) else arg for arg in args]
        return function(*args, **kwargs)
    return wrapper


def patch_openap():
    """Apply the patches the installed OpenAP needs and return a description of each."""
    import openap
    import openap.casadi as oc

    applied = []

    try:
        importlib.import_module("openap.extra.aero")
    except ModuleNotFoundError:
        aero_module = importlib.import_module("openap.aero")
        sys.modules["openap.extra.aero"] = aero_module
        importlib.import_module("openap.extra").aero = aero_module
        applied.append("openap.extra.aero")

    geo = getattr(oc, "geo", None)
    for name in MOVED_TO_GEO:
        if not hasattr(oc.aero, name) and hasattr(geo, name):
            setattr(oc.aero, name, getattr(geo, name))
            applied.append(f"oc.aero.{name}")

    try:
        openap.aero.bearing(0.0, 0.0, [0.0, 1.0], [1.0, 1.0])
    except TypeError:
        for name in LIST_FUNCTIONS:
            setattr(openap.aero, name, _accepting_lists(getattr(openap.aero, name)))
        applied.append("list inputs to openap.aero.distance/bearing")

    return applied


def openap_version():
    try:
        return version("openap")
    except PackageNotFoundError:
        return "unknown"
