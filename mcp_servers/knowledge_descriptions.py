"""LLM-facing text for user-knowledge tools and MCP resources."""

LIST_KNOWLEDGE_TOOL = (
    "Catalog of this account's saved knowledge snippets: id, title, and "
    "updated_at. Use before retrieve_knowledge to see what exists."
)

RETRIEVE_KNOWLEDGE_TOOL = (
    "Search this account's saved knowledge for the question. Returns matching "
    "entries with full text and similarity scores. Optional knowledge_ids "
    "limit which entries are searched. similarity_threshold (default 0.2) "
    "and vector_similarity_weight (default 0.3) control hybrid ranking. "
    "Optional rerank_id uses a rerank model for the vector component."
)

RESOURCE_KNOWLEDGE = (
    "This account's knowledge catalog: id, title, updated_at per entry."
)

RESOURCE_KNOWLEDGE_ENTRY = (
    "One saved knowledge entry's title and full text, or empty if not found."
)
