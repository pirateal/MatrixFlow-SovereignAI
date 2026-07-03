"""
MatrixFlow SovereignAI
========================
Private, local AI stack built on the MatrixFlow RISC-V supercomputer architecture.

Quick usage:
    from src.router.moe_dispatcher import MoEDispatcher
    moe = MoEDispatcher()
    result = moe.chat("Explain Chebyshev DNA compression")

    from src.rag.rag_pipeline import RAGPipeline
    rag = RAGPipeline()
    result = rag.ask("How does the phase router work?")

    from src.agents.sovereign_agent import SovereignAgent
    agent = SovereignAgent()
    agent.run()
"""

__version__  = "1.0.0"
__project__  = "MatrixFlow SovereignAI"
__hardware__ = "RTX 3060 12GB"
__privacy__  = "sovereign_local_only"
__phases__   = 9
__author__   = "MatrixFlow"
