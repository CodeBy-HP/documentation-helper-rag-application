from pydantic import BaseModel, Field


class QueryRouterResponse(BaseModel):
    """Router decision for whether retrieval is needed."""

    retrieval_needed: bool = Field(
        description="True when the query needs documentation retrieval."
    )
    enhanced_queries: list[str] = Field(
        default_factory=list,
        description="Optimized search queries used only when retrieval_needed is True.",
    )
    direct_response: str | None = Field(
        default=None,
        description="Direct assistant response used when retrieval_needed is False.",
    )
