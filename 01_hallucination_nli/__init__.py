from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from .rag_index import (
        CHUNKS_COLUMNS,
        DEFAULT_RETRIEVAL_QUERY,
        RETRIEVED_CONTEXTS_COLUMNS,
        BGEEmbedder,
        Embedder,
        PITVectorIndex,
        RetrievedChunk,
        chunk_filings_sections,
        parse_utc,
        retrieve_for_schedule,
    )
    from .signal_extractor import (
        SIGNAL_COLUMNS,
        LLMClient,
        ParsedSignal,
        QwenLLMClient,
        build_no_retrieval_prompt,
        build_rag_prompt,
        extract_signals,
        parse_signal_response,
    )
except ImportError:
    from rag_index import (
        CHUNKS_COLUMNS,
        DEFAULT_RETRIEVAL_QUERY,
        RETRIEVED_CONTEXTS_COLUMNS,
        BGEEmbedder,
        Embedder,
        PITVectorIndex,
        RetrievedChunk,
        chunk_filings_sections,
        parse_utc,
        retrieve_for_schedule,
    )
    from signal_extractor import (
        SIGNAL_COLUMNS,
        LLMClient,
        ParsedSignal,
        QwenLLMClient,
        build_no_retrieval_prompt,
        build_rag_prompt,
        extract_signals,
        parse_signal_response,
    )

__all__ = [
    "BGEEmbedder",
    "CHUNKS_COLUMNS",
    "DEFAULT_RETRIEVAL_QUERY",
    "Embedder",
    "LLMClient",
    "PITVectorIndex",
    "ParsedSignal",
    "QwenLLMClient",
    "RETRIEVED_CONTEXTS_COLUMNS",
    "RetrievedChunk",
    "SIGNAL_COLUMNS",
    "build_no_retrieval_prompt",
    "build_rag_prompt",
    "chunk_filings_sections",
    "extract_signals",
    "parse_signal_response",
    "parse_utc",
    "retrieve_for_schedule",
]
