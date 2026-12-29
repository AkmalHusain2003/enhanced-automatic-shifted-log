"""Enhanced Automatic Shifted Log Transformer."""

from .EASLT import AutomaticShiftedLogTransformer

__version__ = "1.0.0"
__author__ = "Muhammad Akmal Husain"
__email__ = "akmalhusain2003@gmail.com"
__description__ = "Cross-validated shifted-log transformation with strict inversion"
__url__ = "https://github.com/AkmalHusain2003/enhanced-automatic-shifted-log"
__license__ = "MIT"

__all__ = ["AutomaticShiftedLogTransformer"]


def create_balanced_transformer(random_state=None, **kwargs):
    """Construct a transformer using the conservative default configuration."""
    return AutomaticShiftedLogTransformer(random_state=random_state, **kwargs)


def check_dependencies():
    """Return versions of the package's runtime dependencies."""
    import numpy
    import pandas
    import scipy
    import sklearn

    return {
        "numpy": {"status": "OK", "version": numpy.__version__},
        "pandas": {"status": "OK", "version": pandas.__version__},
        "scipy": {"status": "OK", "version": scipy.__version__},
        "sklearn": {"status": "OK", "version": sklearn.__version__},
    }
