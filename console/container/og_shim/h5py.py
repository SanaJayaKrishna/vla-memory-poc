"""Stub: h5py is not in the Comet venv; obs_utils imports it at top level but only uses it for HDF5 export."""


def __getattr__(name):
    raise ImportError(f"og_shim: h5py.{name} is not available (HDF5 is not used for training)")
