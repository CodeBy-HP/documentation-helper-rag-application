from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore

from src.config import Config
from src.utility import chunk_documents, download_embeddings, load_documents


def main():
    # validate the api keys
    Config.validate()

    # load documents
    documents = load_documents(Config.DATA_PATH)

    # convert documents into chunks
    chunks = chunk_documents(
        documents=documents,
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
    )

    # download embedding model
    embedding = download_embeddings(Config.EMBEDDINGS_MODEL)

    # intializing pincone instance
    pc = Pinecone(api_key=Config.PINECONE_API_KEY)

    index_name = Config.PINECONE_INDEX_NAME

    # create index if not exists
    if not pc.has_index(name=index_name):
        print(f"Creating new Pinecone index: {index_name}")
        pc.create_index(
            name=index_name,
            dimension=Config.PINECONE_DIMENSION,
            metric=Config.PINECONE_METRIC,
            spec=ServerlessSpec(
                cloud=Config.PINECONE_CLOUD,
                region=Config.PINECONE_REGION,
            ),
        )

    # embed docs and store into pinecone
    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embedding,
        index_name=index_name,
    )

    print(f"Ingestion complete. Files: {len(documents)} | Chunks: {len(chunks)}")


if __name__ == "__main__":
    main()
