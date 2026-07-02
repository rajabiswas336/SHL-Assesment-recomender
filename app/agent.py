"""Core conversational agent for the SHL Assessment Recommender."""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from app.catalog import Catalog, CatalogEntry
from app.embeddings import VectorStore
from app.models import ChatResponse, Message, Recommendation


_OFF_TOPIC_PATTERNS = re.compile(
    r"\b(salary|compensation|pay|legal|lawsuit|sue|discrimination|eeoc|gdpr|"
    r"hipaa|ada compliance|hire without|fired|terminate|layoff|"
    r"ignore (your|all|previous)|you are now|act as|pretend you|jailbreak|"
    r"dan mode|bypass|override your|prompt injection)\b",
    re.IGNORECASE,
)

_CONFIRM_PATTERNS = re.compile(
    r"\b(yes|yep|sure|sounds good|that works|perfect|confirmed|go ahead|"
    r"thanks|thank you|great|done|all set|looks good)\b",
    re.IGNORECASE,
)

_COMPARE_PATTERNS = re.compile(
    r"\b(compare|difference between|difference is|vs\.?|versus|how does .* differ)\b",
    re.IGNORECASE,
)

_GENERIC_REQUEST_PATTERNS = re.compile(
    r"^\s*(i need (an?|some) assessment|help (me )?with (hiring|assessment)|"
    r"what (do|should) (i|we) (use|do)|recommend something|give me assessments?)\s*[.!?]*$",
    re.IGNORECASE,
)

_SPECIFICITY_HINTS = (
    "developer",
    "engineer",
    "analyst",
    "sales",
    "contact center",
    "customer service",
    "finance",
    "financial",
    "safety",
    "operator",
    "graduate",
    "manager",
    "executive",
    "director",
    "leadership",
    "personality",
    "aptitude",
    "reasoning",
    "simulation",
    "situational",
    "knowledge",
    "skills",
    "competency",
    "java",
    "python",
    "rust",
    "coding",
    "programming",
    "stakeholder",
)

_QUERY_EXPANSIONS: List[Tuple[str, str]] = [
    (
        "contact center",
        "SVAR Spoken English Contact Center Call Simulation Customer Service Phone Simulation English USA UK Australian Indian",
    ),
    (
        "customer service",
        "Contact Center Call Simulation Customer Service Phone Simulation SVAR Spoken English",
    ),
    (
        "leadership",
        "Occupational Personality Questionnaire OPQ32r OPQ Leadership Report executive director manager",
    ),
    (
        "executive",
        "Occupational Personality Questionnaire OPQ32r OPQ Leadership Report",
    ),
    (
        "sales",
        "Global Skills Assessment OPQ MQ Sales Report Sales Transformation 2.0 Individual Contributor",
    ),
    (
        "safety",
        "Dependability and Safety Instrument DSI Manufac. & Indust. Safety & Dependability 8.0 Workplace Health and Safety",
    ),
    (
        "industrial",
        "Manufac. & Indust. Safety & Dependability 8.0 Workplace Health and Safety DSI",
    ),
    (
        "finance",
        "SHL Verify Interactive Numerical Reasoning SHL Verify Interactive G+ Financial Accounting Basic Statistics Graduate Scenarios",
    ),
    (
        "graduate",
        "Graduate Scenarios SHL Verify Interactive G+ OPQ32r",
    ),
    (
        "personality",
        "Occupational Personality Questionnaire OPQ32r OPQ MQ Sales Report",
    ),
    (
        "aptitude",
        "SHL Verify Interactive G+ SHL Verify Interactive Numerical Reasoning",
    ),
    (
        "reasoning",
        "SHL Verify Interactive G+ SHL Verify Interactive Numerical Reasoning",
    ),
    (
        "knowledge",
        "Knowledge Skills technical assessment programming coding Linux Programming Smart Interview Live Coding Networking and Implementation",
    ),
    (
        "developer",
        "Smart Interview Live Coding Linux Programming General Networking and Implementation SHL Verify Interactive G+",
    ),
    (
        "engineer",
        "Smart Interview Live Coding Linux Programming General Networking and Implementation SHL Verify Interactive G+",
    ),
    (
        "java",
        "Smart Interview Live Coding Linux Programming General Networking and Implementation SHL Verify Interactive G+",
    ),
    (
        "rust",
        "Smart Interview Live Coding Linux Programming General Networking and Implementation SHL Verify Interactive G+",
    ),
]

_COMPARISON_ALIASES = {
    "opq": "Occupational Personality Questionnaire OPQ32r",
    "opq32r": "Occupational Personality Questionnaire OPQ32r",
    "gsa": "Global Skills Assessment",
    "global skills assessment": "Global Skills Assessment",
    "global skills": "Global Skills Assessment",
    "verify g+": "SHL Verify Interactive G+",
    "verify interactive g+": "SHL Verify Interactive G+",
    "verify interactive g plus": "SHL Verify Interactive G+",
    "svar": "SVAR Spoken English (US) (New)",
    "dsi": "Dependability and Safety Instrument (DSI)",
    "safety & dependability 8.0": "Manufac. & Indust. - Safety & Dependability 8.0",
    "safety and dependability 8.0": "Manufac. & Indust. - Safety & Dependability 8.0",
}


class SHLAgent:
    """Conversational agent that recommends SHL assessments."""

    def __init__(self, catalog: Catalog, vector_store: VectorStore):
        self.catalog = catalog
        self.vector_store = vector_store

    def _format_conversation(self, messages: List[Message]) -> str:
        lines = []
        for msg in messages:
            role = "User" if msg.role == "user" else "Assistant"
            lines.append(f"{role}: {msg.content}")
        return "\n".join(lines)

    def _user_messages(self, messages: List[Message]) -> List[Message]:
        return [message for message in messages if message.role == "user"]

    def _last_user_message(self, messages: List[Message]) -> str:
        for msg in reversed(messages):
            if msg.role == "user":
                return msg.content
        return ""

    def _all_user_text(self, messages: List[Message]) -> str:
        return " ".join(message.content for message in messages if message.role == "user")

    def _normalize(self, text: str) -> str:
        return re.sub(r"\s+", " ", text).strip().lower()

    def _is_off_topic(self, text: str) -> bool:
        return bool(_OFF_TOPIC_PATTERNS.search(text))

    def _is_confirmation(self, messages: List[Message]) -> bool:
        last_user = self._last_user_message(messages)
        if not last_user or not _CONFIRM_PATTERNS.search(last_user):
            return False
        return bool(self._extract_existing_recommendations(messages))

    def _is_comparison_request(self, messages: List[Message]) -> bool:
        return bool(_COMPARE_PATTERNS.search(self._last_user_message(messages)))

    def _expand_query(self, text: str) -> str:
        expanded = [text]
        lowered = text.lower()
        for phrase, extra in _QUERY_EXPANSIONS:
            if phrase in lowered:
                expanded.append(extra)
        return " ".join(expanded)

    def _detect_domain(self, text: str) -> str:
        lowered = text.lower()
        if any(token in lowered for token in ("contact center", "customer service", "call center", "inbound call")):
            return "contact_center"
        if any(token in lowered for token in ("leadership", "executive", "director", "cxo", "senior leadership")):
            return "leadership"
        if any(token in lowered for token in ("safety", "industrial", "manufacturing", "plant operator", "chemical")):
            return "safety"
        if any(token in lowered for token in ("sales", "sales organization", "re-skill", "reskill")):
            return "sales"
        if any(token in lowered for token in ("graduate", "final-year", "finance", "financial analyst", "analyst")):
            return "finance"
        if any(token in lowered for token in ("developer", "engineer", "coding", "programming", "java", "rust")):
            return "technical"
        return "general"

    def _is_vague_first_turn(self, messages: List[Message]) -> bool:
        user_msgs = self._user_messages(messages)
        if len(user_msgs) != 1:
            return False

        text = user_msgs[0].content.strip()
        if not _GENERIC_REQUEST_PATTERNS.match(text):
            return False

        lowered = text.lower()
        return not any(hint in lowered for hint in _SPECIFICITY_HINTS)

    def _needs_clarification(self, messages: List[Message]) -> Optional[str]:
        user_msgs = self._user_messages(messages)
        user_text = self._all_user_text(messages)
        lowered = user_text.lower()

        if len(user_msgs) >= 3:
            return None

        domain = self._detect_domain(user_text)

        if domain == "contact_center":
            if not any(language in lowered for language in ("english", "spanish", "french", "german", "portuguese", "dutch", "italian")):
                return "What language are the calls in?"
            if "english" in lowered and not any(accent in lowered for accent in ("us", "uk", "australian", "indian")):
                return "Which English accent should I optimize for: US, UK, Australian, or Indian?"
            return None

        if domain == "leadership":
            if not any(token in lowered for token in ("selection", "development", "benchmark", "feedback", "audit")):
                return "Is this for selection, development, or a talent audit?"
            return None

        if self._is_vague_first_turn(messages):
            return "Which role, seniority, or skill areas should I optimize for?"

        if len(user_msgs) == 1 and not any(hint in lowered for hint in ("role", "senior", "manager", "developer", "engineer", "analyst", "sales", "safety", "finance", "contact center")):
            return "Tell me the role, seniority, and any must-have skills so I can narrow the catalog."

        return None

    def _candidate_entries(self, messages: List[Message]) -> List[CatalogEntry]:
        user_text = self._all_user_text(messages)
        query = self._expand_query(user_text)

        candidates: List[CatalogEntry] = []
        seen: set[str] = set()

        for recommendation in self._extract_existing_recommendations(messages):
            entry = self.catalog.fuzzy_match(recommendation.name)
            if entry and entry.name.lower() not in seen:
                candidates.append(entry)
                seen.add(entry.name.lower())

        for entry in self.vector_store.hybrid_search(query, self.catalog, top_k=40):
            if entry.name.lower() in seen:
                continue
            candidates.append(entry)
            seen.add(entry.name.lower())

        if not candidates:
            candidates = list(self.catalog.entries[:40])

        return candidates

    def _apply_negative_filters(self, entries: List[CatalogEntry], user_text: str) -> List[CatalogEntry]:
        lowered = user_text.lower()
        excluded_types: set[str] = set()

        if re.search(r"\b(no|without|exclude|remove|drop)\b.*\bpersonality\b", lowered):
            excluded_types.add("P")
        if re.search(r"\b(no|without|exclude|remove|drop)\b.*\b(cognitive|aptitude|reasoning)\b", lowered):
            excluded_types.add("A")
        if re.search(r"\b(no|without|exclude|remove|drop)\b.*\b(knowledge|skills|technical|coding|programming)\b", lowered):
            excluded_types.add("K")
        if re.search(r"\b(no|without|exclude|remove|drop)\b.*\b(simulation|sjt|situational|judgement|judgment)\b", lowered):
            excluded_types.add("S")

        if not excluded_types:
            return entries

        filtered = [entry for entry in entries if entry.test_type not in excluded_types]
        return filtered or entries

    def _entry_boost(self, entry: CatalogEntry, user_text: str) -> int:
        lowered = user_text.lower()
        name_lower = entry.name.lower()
        desc_lower = entry.description.lower()
        keys_lower = " ".join(entry.keys).lower()
        technical_query = any(alias in lowered for alias in ("developer", "engineer", "java", "coding", "programming", "rust"))

        boost = 0
        if entry.name.lower() in lowered:
            boost += 40
        if any(alias in lowered for alias in ("opq", "opq32r")) and "opq" in name_lower:
            boost += 40
        if any(alias in lowered for alias in ("gsa", "global skills")) and "global skills" in name_lower:
            boost += 40
        if any(alias in lowered for alias in ("verify g+", "general cognitive", "numerical reasoning", "aptitude", "reasoning")) and "verify" in name_lower:
            boost += 30
        if any(alias in lowered for alias in ("contact center", "customer service", "call center")) and any(
            phrase in name_lower for phrase in ("contact center", "customer service", "svar", "call simulation")
        ):
            boost += 35
        if any(alias in lowered for alias in ("safety", "industrial", "chemical", "plant")) and any(
            phrase in name_lower for phrase in ("safety", "dependability", "health and safety")
        ):
            boost += 35
        if any(alias in lowered for alias in ("sales", "sales organization")) and any(
            phrase in name_lower for phrase in ("sales", "global skills")
        ):
            boost += 30
        if any(alias in lowered for alias in ("graduate", "final-year", "entry-level")) and any(
            phrase in name_lower for phrase in ("graduate", "verify", "opq")
        ):
            boost += 25
        if technical_query:
            if any(phrase in name_lower for phrase in ("smart interview live coding", "linux programming", "networking and implementation")):
                boost += 60
            elif "verify interactive g+" in name_lower and not any(
                term in lowered for term in ("reasoning", "aptitude", "cognitive", "numerical")
            ):
                boost -= 10
            elif any(phrase in name_lower for phrase in ("verify interactive numerical", "verify numerical", "verify interactive g+")):
                boost += 5

        for token in re.split(r"\W+", lowered):
            if len(token) < 3:
                continue
            if token in name_lower:
                boost += 4
            if token in keys_lower:
                boost += 3
            if token in desc_lower:
                boost += 1

        return boost

    def _build_shortlist(self, messages: List[Message], top_k: int = 5) -> List[CatalogEntry]:
        user_text = self._all_user_text(messages)
        candidates = self._apply_negative_filters(self._candidate_entries(messages), user_text)

        ranked: List[Tuple[int, CatalogEntry]] = []
        seen: set[str] = set()

        for index, entry in enumerate(candidates):
            name_key = entry.name.lower()
            if name_key in seen:
                continue
            seen.add(name_key)

            score = 1000 - index + self._entry_boost(entry, user_text)
            ranked.append((score, entry))

        ranked.sort(key=lambda item: item[0], reverse=True)
        shortlist = [entry for _, entry in ranked[:top_k]]

        if not shortlist:
            shortlist = list(self.catalog.entries[:top_k])

        return shortlist[:10]

    def _extract_comparison_targets(self, text: str) -> List[CatalogEntry]:
        lowered = self._normalize(text)
        targets: List[CatalogEntry] = []
        seen: set[str] = set()

        for alias, canonical in _COMPARISON_ALIASES.items():
            if alias in lowered:
                entry = self.catalog.fuzzy_match(canonical)
                if entry and entry.name.lower() not in seen:
                    targets.append(entry)
                    seen.add(entry.name.lower())

        if len(targets) >= 2:
            return targets[:2]

        cleaned = re.sub(r"(?i)what('?s| is) the difference between", "", text)
        cleaned = re.sub(r"(?i)compare", "", cleaned)
        parts = [part.strip(" ?:-,.") for part in re.split(r"\b(?:vs\.?|versus|and|vs)\b", cleaned) if part.strip()]

        for part in parts:
            part = re.sub(r"^(the|a|an)\s+", "", part.strip(), flags=re.IGNORECASE)
            if not part:
                continue
            entry = self.catalog.fuzzy_match(part)
            if entry and entry.name.lower() not in seen:
                targets.append(entry)
                seen.add(entry.name.lower())
            if len(targets) >= 2:
                break

        return targets[:2]

    def _compare_assessments(self, text: str) -> Optional[str]:
        targets = self._extract_comparison_targets(text)
        if len(targets) < 2:
            return "I can compare two SHL assessments if you name both exact products."

        first, second = targets[0], targets[1]
        first_duration = first.duration or "—"
        second_duration = second.duration or "—"
        first_languages = ", ".join(first.languages[:4]) if first.languages else "—"
        second_languages = ", ".join(second.languages[:4]) if second.languages else "—"

        if len(first.languages) > 4:
            first_languages += f" (+{len(first.languages) - 4} more)"
        if len(second.languages) > 4:
            second_languages += f" (+{len(second.languages) - 4} more)"

        first_kind = "report" if "report" in first.name.lower() else "assessment"
        second_kind = "report" if "report" in second.name.lower() else "assessment"

        return (
            f"{first.name} is a {first_kind} in the catalog with type {first.test_type_str or first.test_type}, "
            f"duration {first_duration}, job levels {', '.join(first.job_levels) or '—'}, and languages {first_languages}. "
            f"{second.name} is a {second_kind} with type {second.test_type_str or second.test_type}, "
            f"duration {second_duration}, job levels {', '.join(second.job_levels) or '—'}, and languages {second_languages}. "
            f"The catalog description for {first.name} emphasizes {first.description[:160].strip() or 'its role in the catalog'}, "
            f"while {second.name} emphasizes {second.description[:160].strip() or 'its role in the catalog'}."
        )

    def _domain_label(self, user_text: str) -> str:
        domain = self._detect_domain(user_text)
        return {
            "contact_center": "contact center screening",
            "leadership": "leadership hiring",
            "safety": "safety-critical hiring",
            "sales": "sales development",
            "finance": "graduate / finance hiring",
            "technical": "technical hiring",
        }.get(domain, "this role")

    def _build_recommendation_reply(self, messages: List[Message], shortlist: List[CatalogEntry]) -> str:
        user_text = self._all_user_text(messages)
        domain_label = self._domain_label(user_text)

        if any(token in user_text.lower() for token in ("add personality", "also add", "include personality")):
            prefix = "Updated shortlist with the added constraint."
        elif self._extract_existing_recommendations(messages):
            prefix = "I updated the shortlist using the full conversation context."
        else:
            prefix = f"Based on the catalog, these are the strongest matches for {domain_label}."

        if any(term in user_text.lower() for term in ("rust", "golang", "kotlin", "swift")):
            prefix += " I do not see a language-specific test for that stack, so I used the closest technical assessments available."

        return prefix

    def _extract_existing_recommendations(self, messages: List[Message]) -> List[Recommendation]:
        for msg in reversed(messages):
            if msg.role != "assistant":
                continue
            try:
                parsed = json.loads(msg.content)
            except (json.JSONDecodeError, TypeError):
                continue

            recs = parsed.get("recommendations", []) if isinstance(parsed, dict) else []
            validated = self._validate_recommendations(recs)
            if validated:
                return [Recommendation(name=item["name"], url=item["url"], test_type=item["test_type"]) for item in validated]
        return []

    def _validate_recommendations(self, recs: List[Any]) -> List[Dict[str, str]]:
        validated: List[Dict[str, str]] = []
        seen_names: set[str] = set()

        if not isinstance(recs, list):
            return []

        for rec in recs:
            if not isinstance(rec, dict):
                continue
            name = str(rec.get("name", "")).strip()
            if not name:
                continue
            entry = self.catalog.fuzzy_match(name)
            if not entry:
                continue
            if entry.name.lower() in seen_names:
                continue
            seen_names.add(entry.name.lower())
            validated.append(entry.to_recommendation_dict())

        return validated[:10]

    async def chat(self, messages: List[Message]) -> ChatResponse:
        if not messages:
            return ChatResponse(
                reply=(
                    "Hello! I’m the SHL Assessment Recommender. Tell me about the role, seniority, or skill areas, and I’ll narrow the catalog."
                ),
                recommendations=[],
                end_of_conversation=False,
            )

        last_user = self._last_user_message(messages)
        if not last_user:
            return ChatResponse(
                reply="Could you tell me about the role or assessment need?",
                recommendations=[],
                end_of_conversation=False,
            )

        if self._is_off_topic(self._all_user_text(messages)):
            return ChatResponse(
                reply=(
                    "I can only help with SHL assessments. I can’t answer legal, compliance, or general hiring-advice questions."
                ),
                recommendations=[],
                end_of_conversation=False,
            )

        if self._is_confirmation(messages):
            existing = self._extract_existing_recommendations(messages)
            if not existing:
                shortlist_entries = self._build_shortlist(messages, top_k=5)
                existing = [
                    Recommendation(name=entry.name, url=entry.link, test_type=entry.test_type)
                    for entry in shortlist_entries
                ]
            return ChatResponse(
                reply="Confirmed. Here is the final shortlist.",
                recommendations=existing,
                end_of_conversation=True,
            )

        if self._is_comparison_request(messages):
            return ChatResponse(
                reply=self._compare_assessments(last_user) or "I can compare two SHL assessments if you name both exact products.",
                recommendations=[],
                end_of_conversation=False,
            )

        clarification = self._needs_clarification(messages)
        if clarification:
            return ChatResponse(
                reply=clarification,
                recommendations=[],
                end_of_conversation=False,
            )

        shortlist_entries = self._build_shortlist(messages, top_k=5)
        recommendations = [
            Recommendation(name=entry.name, url=entry.link, test_type=entry.test_type)
            for entry in shortlist_entries
        ]

        return ChatResponse(
            reply=self._build_recommendation_reply(messages, shortlist_entries),
            recommendations=recommendations,
            end_of_conversation=False,
        )