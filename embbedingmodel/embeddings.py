# Load environment variables (e.g., GOOGLE_API_KEY) from a local .env file.
from dotenv import load_dotenv
# Import the Google Generative AI embeddings wrapper from LangChain.
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Read variables from .env into the process environment.
load_dotenv()

# Available Gemini embedding model options:
# gemini-embedding-2
# gemini-embedding-001

# Initialize the embeddings client using the chosen Gemini model.
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

# Generate an embedding for a single sentence (query-style embedding).
query = "What is Generative AI?"

vector = embeddings.embed_query(query)

# Print the vector length (number of dimensions) and the vector values.
print("Embedding dimensions:", len(vector))
print("Embedding vector:", vector)

# Generate embeddings for multiple documents in one batch call.
documents = [
    "LangChain is a framework for building LLM applications.",
    "RAG stands for Retrieval Augmented Generation.",
    "Embeddings convert text into numerical vectors."
]

vectors = embeddings.embed_documents(documents)

# Print how many document embeddings were returned.
print("Number of embeddings:", len(vectors))
# Optionally inspect the full vectors for each document (can be very long).
# print("Embedding vector:", vectors)
