"""Stub: transform_utils only needs torch_compile (identity here)."""


def torch_compile(func=None, *args, **kwargs):
    if func is None:
        return lambda f: f
    return func
