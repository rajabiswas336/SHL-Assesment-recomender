"""SHL Product Catalog management — loading, indexing, and search."""

import json
import os
import re
from typing import List, Dict, Optional, Any


# Map catalog "keys" to short test_type codes
TEST_TYPE_MAP = {
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "S",
    "Competencies": "C",
    "Development & 360": "D",
    "Simulations": "Sim",
    "Assessment Exercises": "E",
}

# Reverse map: code → full name
TEST_TYPE_CODE_MAP = {v: k for k, v in TEST_TYPE_MAP.items()}


class CatalogEntry:
    """A single assessment from the SHL catalog."""

    def __init__(self, data: dict):
        self.entity_id: str = data.get("entity_id", "")
        # Normalize name: collapse any internal newlines/whitespace
        raw_name = data.get("name", "")
        self.name: str = re.sub(r"\s+", " ", raw_name).strip()
        self.link: str = data.get("link", "")
        self.job_levels: List[str] = data.get("job_levels", [])
        self.languages: List[str] = data.get("languages", [])
        # Normalize duration
        raw_duration = data.get("duration", "")
        self.duration: str = re.sub(r"\s+", " ", raw_duration).strip()
        self.remote: str = data.get("remote", "no")
        self.adaptive: str = data.get("adaptive", "no")
        # Normalize description: strip control chars
        raw_desc = data.get("description", "")
        self.description: str = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", raw_desc).strip()
        self.keys: List[str] = data.get("keys", [])

        # Derive test_type codes
        self.test_types: List[str] = []
        for key in self.keys:
            code = TEST_TYPE_MAP.get(key)
            if code and code not in self.test_types:
                self.test_types.append(code)
        # Primary test type (first one)
        self.test_type: str = self.test_types[0] if self.test_types else "K"
        # Comma-separated multi-type string (e.g. "K,S")
        self.test_type_str: str = ",".join(self.test_types)

    def to_search_text(self) -> str:
        """Create a rich searchable text for embedding."""
        parts = [
            f"Assessment: {self.name}",
            f"Description: {self.description}",
            f"Category: {', '.join(self.keys)}",
            f"Job Levels: {', '.join(self.job_levels)}",
            f"Duration: {self.duration}",
            f"Remote Testing: {self.remote}",
            f"Adaptive/IRT: {self.adaptive}",
        ]
        if self.languages:
            parts.append(f"Languages: {', '.join(self.languages[:8])}")
        return " | ".join(parts)

    def to_context_string(self) -> str:
        """Compact context string for LLM prompts."""
        langs_str = ", ".join(self.languages[:4]) if self.languages else "—"
        if len(self.languages) > 4:
            langs_str += f" (+{len(self.languages)-4} more)"
        return (
            f"• {self.name} ({self.test_type_str})\n"
            f"  Type: {', '.join(self.keys)}\n"
            f"  Description: {self.description[:250]}\n"
            f"  Job Levels: {', '.join(self.job_levels) or '—'}\n"
            f"  Duration: {self.duration or '—'} | Remote: {self.remote} | Adaptive: {self.adaptive}\n"
            f"  Languages: {langs_str}\n"
            f"  URL: {self.link}"
        )

    def to_recommendation_dict(self) -> dict:
        """Convert to the API recommendation response format."""
        return {
            "name": self.name,
            "url": self.link,
            "test_type": self.test_type,
        }


class Catalog:
    """Manages the SHL product catalog."""

    def __init__(self):
        self.entries: List[CatalogEntry] = []
        self._name_index: Dict[str, CatalogEntry] = {}
        self._name_lower_index: Dict[str, CatalogEntry] = {}
        self._id_index: Dict[str, CatalogEntry] = {}

    def load(self, filepath: str = None):
        """Load the catalog from a JSON file, tolerating control characters."""
        if filepath is None:
            filepath = os.path.join(
                os.path.dirname(os.path.dirname(__file__)), "data", "shl_catalog.json"
            )

        # Read as bytes first to handle encoding issues
        with open(filepath, "rb") as f:
            raw_bytes = f.read()

        # Decode with replacement for any bad bytes
        text = raw_bytes.decode("utf-8", errors="replace")

        # Parse with strict=False to allow control characters inside strings
        data = json.loads(text, strict=False)

        self.entries = []
        self._name_index = {}
        self._name_lower_index = {}
        self._id_index = {}

        for item in data:
            if item.get("status") != "ok":
                continue
            entry = CatalogEntry(item)
            if not entry.name or not entry.link:
                continue
            self.entries.append(entry)
            self._name_index[entry.name] = entry
            self._name_lower_index[entry.name.lower()] = entry
            self._id_index[entry.entity_id] = entry

        print(f"Loaded {len(self.entries)} assessments from catalog")

    def get_by_name(self, name: str) -> Optional[CatalogEntry]:
        """Look up an assessment by name (case-insensitive, normalized)."""
        if not name:
            return None
        normalized = re.sub(r"\s+", " ", name).strip().lower()
        return self._name_lower_index.get(normalized)

    def get_by_id(self, entity_id: str) -> Optional[CatalogEntry]:
        """Look up an assessment by entity_id."""
        return self._id_index.get(entity_id)

    def get_all_names(self) -> List[str]:
        """Return all assessment names in the catalog."""
        return [e.name for e in self.entries]

    def search_keyword(self, query: str, top_k: int = 25) -> List[CatalogEntry]:
        """Keyword-based search across name, description, and keys."""
        query_lower = query.lower()
        # Split into meaningful terms (skip very short words)
        query_terms = [t for t in re.split(r"[\s,;]+", query_lower) if len(t) >= 2]

        scored: List[tuple] = []
        for entry in self.entries:
            name_lower = entry.name.lower()
            desc_lower = entry.description.lower()
            keys_lower = " ".join(entry.keys).lower()
            levels_lower = " ".join(entry.job_levels).lower()

            score = 0
            for term in query_terms:
                # Exact name word match is highest value
                if re.search(r"\b" + re.escape(term) + r"\b", name_lower):
                    score += 5
                elif term in name_lower:
                    score += 3
                # Key/type match
                if re.search(r"\b" + re.escape(term) + r"\b", keys_lower):
                    score += 3
                # Description match
                if re.search(r"\b" + re.escape(term) + r"\b", desc_lower):
                    score += 1
                # Job level match
                if re.search(r"\b" + re.escape(term) + r"\b", levels_lower):
                    score += 2

            if score > 0:
                scored.append((score, entry))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [entry for _, entry in scored[:top_k]]

    def filter_by_type(self, entries: List[CatalogEntry], type_keys: List[str]) -> List[CatalogEntry]:
        """Filter entries by assessment type keys."""
        type_keys_lower = [k.lower() for k in type_keys]
        return [
            e for e in entries
            if any(k.lower() in type_keys_lower for k in e.keys)
        ]

    def filter_by_job_level(self, entries: List[CatalogEntry], levels: List[str]) -> List[CatalogEntry]:
        """Filter entries by job level."""
        levels_lower = [lv.lower() for lv in levels]
        return [
            e for e in entries
            if any(lv.lower() in levels_lower for lv in e.job_levels)
        ]

    def get_all_types(self) -> List[str]:
        """Get all unique assessment type keys."""
        types: set = set()
        for entry in self.entries:
            types.update(entry.keys)
        return sorted(types)

    def get_all_job_levels(self) -> List[str]:
        """Get all unique job levels."""
        levels: set = set()
        for entry in self.entries:
            levels.update(entry.job_levels)
        return sorted(levels)

    def fuzzy_match(self, name: str) -> Optional["CatalogEntry"]:
        """
        Try to find a catalog entry by approximate name matching.
        Tries: exact (case-insensitive), substring containment, token overlap.
        """
        if not name:
            return None

        name_norm = re.sub(r"\s+", " ", name).strip().lower()

        # 1. Exact case-insensitive
        if name_norm in self._name_lower_index:
            return self._name_lower_index[name_norm]

        # 2. Catalog name contains the given name or vice versa
        for entry in self.entries:
            entry_lower = entry.name.lower()
            if name_norm in entry_lower or entry_lower in name_norm:
                return entry

        # 3. Token overlap ≥ 60%
        name_tokens = set(re.split(r"\W+", name_norm)) - {"", "the", "a", "an", "and"}
        best_score = 0.0
        best_entry = None
        for entry in self.entries:
            entry_tokens = set(re.split(r"\W+", entry.name.lower())) - {"", "the", "a", "an", "and"}
            if not entry_tokens:
                continue
            intersection = name_tokens & entry_tokens
            union = name_tokens | entry_tokens
            score = len(intersection) / len(union) if union else 0.0
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_score >= 0.5 and best_entry:
            return best_entry

        return None

    def validate_recommendation(self, name: str) -> Optional[Dict[str, Any]]:
        """Validate a recommendation name against the catalog and return its data dict."""
        entry = self.fuzzy_match(name)
        if entry:
            return entry.to_recommendation_dict()
        return None
