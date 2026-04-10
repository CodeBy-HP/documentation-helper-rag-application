from collections import defaultdict
import json
import uuid

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_huggingface import HuggingFaceEmbeddings

_CHAT_HISTORIES = defaultdict(list)

def _sse(payload: dict) -> str:
    """Format one payload as an SSE data event."""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def load_documents(data_path: str):
    """
    About: load files from folder as langchain documents
    Input: data_path (str)
    Output: list[Document] 
    """
    loader = DirectoryLoader(
        data_path,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )
    return loader.load()


def chunk_documents(documents, chunk_size: int, chunk_overlap: int):
    """
    About: split documents into chunks
    Input: documents, chunk_size (int), chunk_overlap (int)
    Output: list[Document]
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def download_embeddings(model_name: str):
    """
    About: create huggingface embedding model instance
    Input: model_name (str) 
    Output: HuggingFaceEmbeddings
    """
    return HuggingFaceEmbeddings(model_name=model_name)


def build_context(docs) -> str:
    """
    About: joins retrieved documents into one context string
    Input: docs (list[Document])
    Output: str
    """
    return "\n\n".join(doc.page_content for doc in docs)


def stream_chat_events(llm, messages, docs, on_complete=None):
    """
    About: streams LLM tokens as SSE events and ends with sources
    Input: llm, messages, docs
    Output: generator[str]
    """
    full_text = ""
    try:
        for chunk in llm.stream(messages):
            token = chunk.content or ""
            if not isinstance(token, str):
                token = str(token)
            if token:
                full_text += token
                yield _sse({"token": token})

        if on_complete:
            on_complete(full_text)
        yield _sse({"done": True})
    except Exception as exc:
        yield _sse({"error": str(exc), "done": True})


def stream_direct_response(answer: str, on_complete=None):
    """
    About: streams a direct assistant response without retrieval sources
    Input: answer (str)
    Output: generator[str]
    """
    try:
        if answer:
            yield _sse({"token": answer})
        if on_complete:
            on_complete(answer)
        yield _sse({"done": True})
    except Exception as exc:
        yield _sse({"error": str(exc), "done": True})


def create_session_id() -> str:
    """
    About: creates a new session id for one browser chat session
    Input: none
    Output: str
    """
    return str(uuid.uuid4())


def get_history(session_id: str):
    """
    About: gets history list for a session and creates it if missing
    Input: session_id (str)
    Output: list[dict]
    """
    return _CHAT_HISTORIES[session_id]


def build_messages(system_prompt: str, context: str, user_message: str, history):
    """
    About: builds final LLM messages with system prompt, memory, and current question
    Input: system_prompt (str), context (str), user_message (str), history (list[dict])
    Output: list[dict]
    """
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append(
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion:\n{user_message}",
        }
    )
    return messages


def build_router_messages(system_prompt: str, user_message: str, history):
    """
    About: builds router messages with prompt, history, and current question
    Input: system_prompt (str), user_message (str), history (list[dict])
    Output: list[dict]
    """
    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})
    return messages


def update_chat_history(
    session_id: str, user_message: str, assistant_message: str, max_messages: int = 10
):
    """
    About: updates chat history and keeps only recent messages
    Input: session_id (str), user_message (str), assistant_message (str), max_messages (int)
    Output: none
    """
    history = get_history(session_id)
    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": assistant_message})
    if len(history) > max_messages:
        del history[:-max_messages]
