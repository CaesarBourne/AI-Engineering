import chromadb

from pathlib import Path
from sentence_transformers import SntenceTransformer

model = SenetenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(
    path="./chromadb"
)

collection = client.get_or_create_collection(
    name="fintech_docuemntd_v1",
    metadata={"hnsw:space": "cosine"}
)

def chunk_text( text : str,
                chunk_size : int = 500,
                 overlap: int = 100) -> list[str]:
    
    if chunk_size <= 0 : 
        raise ValueError("Chunk size is less than 1")

    if overlap < 0 or overlap >=  chunk_size:
        raise ValueError("Invalid overlap is passed")

        chunkList = []

        start  = 0

        while start < len(text):
            end = start  + chunk_size
            chunk = text[start:end]

            if chunk.strip():
                chunkList.append(chunk)

            start += chunk_size - overlap
                
        return chunkList;

def ingest_documents():

    document_dir = Path("documents")

    all_chunks = []
    all_ids = []
    all_metadata = []

    for file_path in document_dir.glob("*.txt"):

        text = file_path.read_text(encoding="utf-8")

        chunkList = chunk_text(text)

        for index, chunk in enumerate(chunkList):

            chunk_id = f"{file_path.stem}_{index}"

            all_chunks.append(chunk)

            all_ids.append(chunk_id)

            all_metadata.append({
                "source" : file_path.name,
                "chunk_index" : index
            })
    if not all_chunks:
        print("Sorry no documents fiund here")
        return;

    embeddings =  model.encode(
        all_chunks,
        normalize_embeddings=True
    )

    collection.upsert(
        ids=all_ids,
        documents=all_chunks,
        embeddings=embeddings.tolist(),
        metadatas=all_metadata
    )

    print("Chunks ingested", len(all_chunks))

    
if __name__ == "__main__":
    ingest_docuemnts()
