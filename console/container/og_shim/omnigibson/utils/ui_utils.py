"""Stub: create_module_logger as a plain logging logger."""
import logging


def create_module_logger(module_name=None, *args, **kwargs):
    return logging.getLogger(module_name)
