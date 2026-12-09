"""MS-DiffNet: Multi-Source Difference-Space Connectome Adaptation Framework."""
from .model import MSDiffNet, adapt_diff_coral, backproject_edge_weights

__all__ = ["MSDiffNet", "adapt_diff_coral", "backproject_edge_weights"]
