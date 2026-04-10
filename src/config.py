import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    """Central configuration for ingestion + chatbot app."""

    # Pinecone
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
    PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "doc-helper")
    PINECONE_CLOUD = os.getenv("PINECONE_CLOUD", "aws")
    PINECONE_REGION = os.getenv("PINECONE_REGION", "us-east-1")
    PINECONE_METRIC = os.getenv("PINECONE_METRIC", "cosine")
    PINECONE_DIMENSION = 384

    # Embeddings
    EMBEDDINGS_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "5"))

    # Azure OpenAI
    AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
    AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
    AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")
    AZURE_OPENAI_API_VERSION=os.getenv("AZURE_OPENAI_API_VERSION")
    LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.2"))
    CHAT_WINDOW_MESSAGES = int(os.getenv("CHAT_WINDOW_MESSAGES", "10"))
    

    # Ingestion
    CHUNK_SIZE = 900
    CHUNK_OVERLAP = 150
    DATA_PATH = "data/python-3.14-docs-text"
    PORT = int(os.getenv("PORT", "8000"))

    @classmethod
    def validate(cls):
        """Fail fast if required environment variables are missing."""
        if not cls.PINECONE_API_KEY:
            raise ValueError("PINECONE_API_KEY not found in environment variables")
        if not cls.AZURE_OPENAI_API_KEY:
            raise ValueError("AZURE_OPENAI_API_KEY not found in environment variables")
        if not cls.AZURE_OPENAI_ENDPOINT:
            raise ValueError("AZURE_OPENAI_ENDPOINT not found in environment variables")
        if not cls.AZURE_OPENAI_DEPLOYMENT:
            raise ValueError("AZURE_OPENAI_DEPLOYMENT not found in environment variables")
        return True
