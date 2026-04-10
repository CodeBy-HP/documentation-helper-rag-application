from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from langchain_openai import AzureChatOpenAI
from langchain_pinecone import PineconeVectorStore

from src.config import Config
from src.prompt import SYSTEM_PROMPT

from src.utility import (
    build_context,
    build_messages,
    create_session_id,
    download_embeddings,
    get_history,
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

    # retrieve  the matching documents from pinecone
    docs = retriever.invoke(message)

    # merging the retrieved docs
    context = build_context(docs)

    # get the history of current user
    history = get_history(session_id)

    # build the prompt for LLM
    messages = build_messages(SYSTEM_PROMPT, context, message, history)

    # update the chat history window
    def on_complete(answer: str):
        update_chat_history(
            session_id=session_id,
            user_message=message,
            assistant_message=answer,
            max_messages=Config.CHAT_WINDOW_MESSAGES,
        )

    # stream the LLM response
    stream = stream_chat_events(
        llm=llm,
        messages=messages,
        docs=docs,
        on_complete=on_complete,
    )

    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


if __name__ == "__main__":
    import uvicorn
    Config.validate()

    uvicorn.run(app, host="0.0.0.0", port=Config.PORT)
