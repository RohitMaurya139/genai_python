from dotenv import load_dotenv
load_dotenv()
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain.chat_models import init_chat_model
#  NVIDIA (Nemotron 3.5 Super VL 120B - reasoning + multimodal)
nvidia_model = ChatNVIDIA(
    model="nvidia/nemotron-3.5-super-vl-120b-a12b",
)

# Build a model via the generic factory, selecting the provider by name.
# This lets you switch models/providers without importing a provider-specific class.
model = init_chat_model(
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    model_provider="nvidia",
    temperature=0.7,
    timeout=30,
    max_tokens=1000,
)

result=nvidia_model.invoke(input="what is data science")
print(result.content)
response=model.invoke(input="who is virat kholi?")
# Print the response text.
print(response.content)