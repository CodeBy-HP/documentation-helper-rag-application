import json

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from langchain_openai import AzureChatOpenAI
from langchain_pinecone import PineconeVectorStore

from src.config import Config
from src.prompt import ROUTER_PROMPT, SYSTEM_PROMPT
from src.schema import QueryRouterResponse

from src.utility import (
    build_context,
    build_messages,
    build_router_messages,
    create_session_id,
    download_embeddings,
    get_history,
    stream_direct_response,
    stream_chat_events,
    update_chat_history,
)

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}

# intialize fastapi
app = FastAPI(title="Documentation Helper", version="1.0.0")

# intialize jinja UI
templates = Jinja2Templates(directory="templates")

# load embedding model
embeddings = download_embeddings(Config.EMBEDDINGS_MODEL)

# intialize pinecone
vector_store = PineconeVectorStore.from_existing_index(
    index_name=Config.PINECONE_INDEX_NAME,
    embedding=embeddings,
)

# intialize retriever
retriever = vector_store.as_retriever(search_kwargs={"k": Config.RETRIEVAL_K})

# intialize LLM
llm = AzureChatOpenAI(
    azure_deployment=Config.AZURE_OPENAI_DEPLOYMENT,
    temperature=Config.LLM_TEMPERATURE,
    api_version=Config.AZURE_OPENAI_API_VERSION,
)
router_llm = llm.with_structured_output(QueryRouterResponse)


def sse(payload: dict) -> str:
    """Format payload as an SSE data event."""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


# base endpoint
@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    """Render chatbot page."""
    # create unique session id
    session_id = create_session_id()

    return templates.TemplateResponse(
        "index.html",
        {"request": request, "session_id": session_id},
    )


# chat endpoint
@app.post("/chat")
async def chat(message: str = Form(...), session_id: str = Form(...)):
    """Stream assistant response for a single user message."""

    # get the history of current user
    history = get_history(session_id)

    # decide if retrieval is needed
    router_messages = build_router_messages(ROUTER_PROMPT, message, history)

    raw_router_result = router_llm.invoke(router_messages)

    if isinstance(raw_router_result, QueryRouterResponse):
        router_result = raw_router_result
    else:
        router_result = QueryRouterResponse.model_validate(raw_router_result)

    # update the chat history window
    def on_complete(answer: str):
        update_chat_history(
            session_id=session_id,
            user_message=message,
            assistant_message=answer,
            max_messages=Config.CHAT_WINDOW_MESSAGES,
        )

    if not router_result.retrieval_needed:
        direct_answer = router_result.direct_response or "Hello! How can I help you today?"
        def direct_stream():
            yield sse({"status": "Generating response..."})
            yield from stream_direct_response(answer=direct_answer, on_complete=on_complete)

        stream = direct_stream()
    else:
        def retrieval_stream():
            yield sse({"status": "Retrieving documents..."})

            # retrieve docs from enhanced query list (fallback to user query)
            search_queries = router_result.enhanced_queries or [message]
            docs = []
            for query in search_queries[:3]:
                docs.extend(retriever.invoke(query))

            # merge docs into context and build final QA prompt
            context = build_context(docs)
            messages = build_messages(SYSTEM_PROMPT, context, message, history)

            yield sse({"status": "Generating response..."})

            # stream the LLM response
            yield from stream_chat_events(
                llm=llm,
                messages=messages,
                docs=docs,
                on_complete=on_complete,
            )

        stream = retrieval_stream()

    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


if __name__ == "__main__":
    import uvicorn
    Config.validate()

    uvicorn.run(app, host="0.0.0.0", port=Config.PORT)
