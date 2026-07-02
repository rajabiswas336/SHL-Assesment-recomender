"""Lightweight lexical search for the SHL catalog."""

import re
from typing import List, Tuple

from app.catalog import Catalog, CatalogEntry


class VectorStore:
    """Local search helper for the SHL catalog.

    The original project used external embedding downloads at startup, which are
    brittle in a cold-start evaluator. This implementation keeps the same public
    surface but falls back to deterministic lexical scoring only.
    """

    def __init__(self):
        self.entries: List[CatalogEntry] = []
        self._texts: List[str] = []

    def build(self, catalog: Catalog):
        """Prepare cached searchable text for each catalog entry."""
        self.entries = list(catalog.entries)
        self._texts = [entry.to_search_text().lower() for entry in self.entries]
        print(f"Prepared lexical index for {len(self.entries)} assessments")

    def search(self, query: str, top_k: int = 20) -> List[Tuple[CatalogEntry, float]]:
        """Lexical search returning (entry, score) pairs."""
        if not self.entries:
            return []

        query_lower = query.lower()
        query_terms = [term for term in re.split(r"[\s,;:./\\|()\[\]{}<>\-]+", query_lower) if len(term) >= 2]

        scored: List[Tuple[float, CatalogEntry]] = []
        for entry, text in zip(self.entries, self._texts):
            score = 0.0
            name_lower = entry.name.lower()
            keys_lower = " ".join(entry.keys).lower()
            levels_lower = " ".join(entry.job_levels).lower()

            for term in query_terms:
                if term in name_lower:
                    score += 4.0
                if term in keys_lower:
                    score += 3.0
                if term in levels_lower:
                    score += 2.0
                if term in text:
                    score += 1.0

            if score > 0:
                scored.append((score, entry))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [(entry, score) for score, entry in scored[:top_k]]

    def hybrid_search(
        self,
        query: str,
        catalog: Catalog,
        top_k: int = 25,
    ) -> List[CatalogEntry]:
        """
        Combine lexical and keyword search with score fusion.
        This keeps retrieval deterministic and fully local.
        """
        lexical_results = self.search(query, top_k=top_k)
        lex_map: dict = {e.entity_id: (e, s) for e, s in lexical_results}

        keyword_results = catalog.search_keyword(query, top_k=top_k)
        kw_rank_map: dict = {e.entity_id: rank for rank, e in enumerate(keyword_results)}

        all_ids = set(lex_map.keys()) | set(kw_rank_map.keys())
        scored: List[tuple] = []

        for eid in all_ids:
            fused_score = 0.0
            entry = None

            if eid in lex_map:
                entry, lex_score = lex_map[eid]
                fused_score += lex_score * 2.0

            if eid in kw_rank_map:
                rank = kw_rank_map[eid]
                kw_score = (top_k - rank) / top_k
                fused_score += kw_score
                if entry is None:
                    entry = keyword_results[rank]

            if entry:
                scored.append((fused_score, entry))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [entry for _, entry in scored[:top_k]]
