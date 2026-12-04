# Load environment variables (e.g., HUGGINGFACEHUB_API_TOKEN) from a local .env file.
from dotenv import load_dotenv
# Import the chat wrapper and the hosted Hugging Face endpoint integration.
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

# Read variables from .env into the process environment.
load_dotenv()

# Connect to a hosted Hugging Face model via its repository id (serverless inference).
llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-V4-Flash",
)

# Wrap the endpoint in a chat interface so it accepts chat-style messages.
model = ChatHuggingFace(llm=llm)


# Send a prompt to the model and get the response.
response = model.invoke("Why do parrots talk?")

# Print the text content of the response.
print(response.content)
