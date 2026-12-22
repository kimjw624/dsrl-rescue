"""PX4 offboard bridge of the DSRL-Rescue filter.

Single-threaded BLAS, set here because this runs before any node imports numpy: older OpenBLAS builds spread even a
small matrix product over every core and keep those threads spinning, which starves the simulator or the flight
computer. The core package `dsrl_rescue` is normally installed with pip (install/setup.sh); without that, set
DSRL_RESCUE_ROOT to the repository.
"""
import os as _os
import sys as _sys

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    _os.environ.setdefault(_var, "1")
_root = _os.environ.get("DSRL_RESCUE_ROOT", "")
if _root and _root not in _sys.path:
    _sys.path.insert(0, _root)
