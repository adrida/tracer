import sys as _sys
import types as _types

from tracer.fit.surrogate import search_best_surrogate
from tracer.fit.pipeline import fit_frontier, build_l2d, build_rsb, build_global

__all__ = ["search_best_surrogate", "fit_frontier", "build_l2d", "build_rsb", "build_global"]


class _CallableFit(_types.ModuleType):
    """Keep ``tracer.fit(...)`` working when this subpackage hides the function.

    Importing any ``tracer.fit`` submodule (``tracer.runtime.router`` does) binds
    this module as ``tracer.fit``. Until ``tracer.api`` is loaded and restores the
    function, forward calls to it.
    """

    def __call__(self, *args, **kwargs):
        from tracer.api import fit
        return fit(*args, **kwargs)


_sys.modules[__name__].__class__ = _CallableFit
