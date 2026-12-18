"""Run-time checker applied to every annotated function while the tests run. Training does not use it."""

from beartype import BeartypeConf, beartype

# An int is a valid float, as it is for Pyright.
check = beartype(conf=BeartypeConf(is_pep484_tower=True))
