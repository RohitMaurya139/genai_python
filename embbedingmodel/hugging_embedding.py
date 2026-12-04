# Import the HuggingFace embeddings wrapper from LangChain.
# This class loads a local (or downloadable) sentence-transformer model and
# exposes methods to turn text into dense numerical vectors.
from langchain_huggingface import HuggingFaceEmbeddings

# Load the Google "embeddinggemma-2" embedding model.
# The model is downloaded/cached locally and is reused across all embedding calls.
embeddings = HuggingFaceEmbeddings(model_name="google/embeddinggemma-2")

# Generate a single embedding vector for one query string.
# embed_query() is optimized for search queries (as opposed to stored documents).
query_embedding = embeddings.embed_query("What is a sentence embedding?")

# Report the dimensionality of the embedding and print the raw vector itself.
print("Embedding dimensions:", len(query_embedding))
print("Embedding vector:", query_embedding)

# Generate embeddings for a batch of documents in a single call.
# embed_documents() is optimized for the corpus/documents you will index or compare against.
doc_embeddings = embeddings.embed_documents(
    [
        "Sentence embeddings map text to dense vectors.",
        "LangChain provides a standard Embeddings interface.",
    ]
)

# Print how many document embeddings were generated.
print("Number of embeddings:", len(doc_embeddings))
# Optionally inspect the full vectors for each document (can be very long).
# print("Embedding vector:", doc_embeddings)
