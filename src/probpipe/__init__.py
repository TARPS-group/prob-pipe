"""A probabilistic workflow language for Python.

The top-level package gives the version of ProbPipe that is installed, as
``__version__``.

Examples
--------
>>> import probpipe
>>> probpipe.__version__
'...'
"""

import importlib.metadata

__version__ = importlib.metadata.version('probpipe')
