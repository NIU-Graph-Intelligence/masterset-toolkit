"""
Semantic-Factorizer Package
Decompose paper metadata (title + abstract) into structured facet JSONs
(task, method, datasets, key terms, expected baselines, contribution)
using a local open-weight LLM.
"""

from .config import Config
from .processor import SemanticFactorizerProcessor

__version__ = "1.0.0"
__all__ = ["SemanticFactorizerProcessor", "Config"]
