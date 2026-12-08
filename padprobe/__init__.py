"""padprobe: what does a detector's representation encode beyond its task?

Measures how linearly recoverable a nuisance label (e.g. dataset/corpus) and a
task label (e.g. attack type) are from frozen features and from detection
heads trained on top of them.
"""

from .config import Config
from .data import Data, cell_table, load
from .heads import TrainConfig

__version__ = "0.1.0"
__all__ = ["Config", "Data", "TrainConfig", "cell_table", "load"]
