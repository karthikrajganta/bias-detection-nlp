from .cda import (
    CDARecord,
    CDAStats,
    augment_corpus,
    build_swap_map,
    contains_gendered_terms,
    corpus_from_file,
    corpus_from_winobias,
    save_corpus,
    swap_text,
)

__all__ = [
    "swap_text",
    "build_swap_map",
    "contains_gendered_terms",
    "augment_corpus",
    "corpus_from_winobias",
    "corpus_from_file",
    "save_corpus",
    "CDARecord",
    "CDAStats",
]
