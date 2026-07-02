# SHL Assessment Recommender Approach

## Overview
I built the service as a stateless FastAPI app with two endpoints: `GET /health` and `POST /chat`. The chat endpoint consumes the full conversation history on every request and returns a schema-stable JSON response with `reply`, `recommendations`, and `end_of_conversation`.

## Retrieval and Grounding
The entire SHL catalog is loaded from `data/shl_catalog.json` at startup and converted into an in-memory catalog object. I replaced the original dependency-heavy embedding startup with a fully local retrieval layer that combines catalog keyword search with deterministic lexical scoring. This keeps startup reliable in constrained environments and makes every recommendation traceable to catalog rows only.

To improve recall, I used query expansion for common intent buckets such as technical hiring, contact center screening, leadership, sales, safety, and graduate finance roles. The ranking layer also applies small, domain-specific boosts so obvious matches surface first without allowing hallucinated items.

## Conversation Policy
The agent uses a rule-based decision layer rather than a free-form generative response. It does four things:

- Clarifies when the user is too vague to recommend safely.
- Recommends a shortlist of 1 to 10 catalog items once enough context is available.
- Refines the shortlist when the user adds or removes constraints.
- Compares named assessments using only catalog fields such as type, duration, job levels, languages, and descriptions.

The service refuses off-topic requests such as legal, compliance, or general hiring advice, and it ignores prompt-injection style instructions.

## What Did Not Work
The first version relied on Gemini for search-query generation and final response shaping. That approach was fragile for a cold-start evaluator because it introduced network dependency, startup latency, and inconsistent schema output. I also found that pure embedding-based retrieval was unnecessary for the evaluation traces and made deployment riskier than a deterministic local ranker.

## Evaluation
I validated the agent against the provided sample conversation traces and then ran smoke tests for the main behaviors:

- vague request -> clarification only
- technical hiring -> ranked shortlist
- comparison question -> grounded comparison
- off-topic request -> refusal
- confirmation -> final shortlist with `end_of_conversation = true`

I also checked that all recommendation URLs come from the scraped catalog and that the API response matches the required schema.

## Tools Used
I used AI-assisted coding help to restructure the agent and to tighten the behavior policy, but the final implementation is a direct, reviewable code path with local retrieval and explicit conversation rules.