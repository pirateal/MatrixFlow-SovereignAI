"""
MatrixFlow SovereignAI - Package Init
Version, authorship, and exports.
"""

__version__ = "1.0.0"
__author__ = "MatrixFlow Team"
__description__ = (
    "Sovereign local AI stack with Chebyshev DNA routing, RAG, and autonomous agents"
)

from .router.chebyshev_router import ChebyshevDNARouter
from .router.ollama_client import OllamaClient
from .router.moe_dispatcher import MoEDispatcher

__all__ = ["ChebyshevDNARouter", "OllamaClient", "MoEDispatcher"]
