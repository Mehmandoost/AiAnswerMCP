"""Build the user-knowledge FastMCP app."""

from __future__ import annotations

from mcp_servers.knowledge_descriptions import (
    LIST_KNOWLEDGE_TOOL,
    RESOURCE_KNOWLEDGE,
    RESOURCE_KNOWLEDGE_ENTRY,
    RETRIEVE_KNOWLEDGE_TOOL,
)
from mcp_servers.knowledge_handlers import (
    list_knowledge,
    resource_knowledge_catalog,
    resource_knowledge_entry,
    retrieve_knowledge,
)


def build_knowledge_mcp():
    from mcp_servers.sdk import get_fastmcp_class

    FastMCP = get_fastmcp_class()
    mcp = FastMCP("knowledge", json_response=True)
    mcp.settings.streamable_http_path = "/"

    @mcp.tool(name="list_knowledge")
    def list_knowledge_tool() -> dict:
        f"""{LIST_KNOWLEDGE_TOOL}"""
        return list_knowledge()

    @mcp.tool(name="retrieve_knowledge")
    def retrieve_knowledge_tool(
        question: str,
        knowledge_ids: list[str] | None = None,
        page: int | None = None,
        page_size: int | None = None,
        similarity_threshold: float | None = None,
        vector_similarity_weight: float | None = None,
        rerank_id: str | None = None,
    ) -> dict:
        f"""{RETRIEVE_KNOWLEDGE_TOOL}"""
        return retrieve_knowledge(
            question,
            knowledge_ids=knowledge_ids,
            page=page,
            page_size=page_size,
            similarity_threshold=similarity_threshold,
            vector_similarity_weight=vector_similarity_weight,
            rerank_id=rerank_id,
        )

    @mcp.resource("aianswer://knowledge")
    def knowledge_catalog_resource() -> str:
        f"""{RESOURCE_KNOWLEDGE}"""
        return resource_knowledge_catalog()

    @mcp.resource("aianswer://knowledge/{knowledge_id}")
    def knowledge_entry_resource(knowledge_id: str) -> str:
        f"""{RESOURCE_KNOWLEDGE_ENTRY}"""
        return resource_knowledge_entry(knowledge_id)

    @mcp.prompt()
    def what_knowledge_is_saved() -> str:
        return (
            "Use list_knowledge or the knowledge catalog resource to summarize "
            "what this account has saved."
        )

    @mcp.prompt()
    def answer_from_knowledge() -> str:
        return (
            "Use retrieve_knowledge with the caller's question, then answer "
            "using only matching saved knowledge."
        )

    return mcp
