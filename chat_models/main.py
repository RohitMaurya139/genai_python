# Load environment variables (API keys) from a local .env file.
from dotenv import load_dotenv

# Import chat model integrations from various providers.
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_mistralai import ChatMistralAI
from langchain_openai import ChatOpenAI
from langchain.chat_models import init_chat_model
from langchain_nvidia_ai_endpoints import ChatNVIDIA

# Read variables from .env into the process environment.
load_dotenv()

# 1. Groq (GPT-OSS 120B - flagship production model)
# temperature=2 makes output highly random/creative; max_tokens caps response length.
groq_model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=2,
    max_tokens=50

)

# 2. Google Gemini (Gemini 4 Hydrogen - default general-purpose)
gemini_model = ChatGoogleGenerativeAI(
    model="gemini-4-hydrogen",
)

# 3. Mistral (Mistral Small 4 - open-source, Apache 2.0)
mistral_model = ChatMistralAI(
    model="mistral-small-2603",
)

# 4. NVIDIA (Nemotron 3.5 Super VL 120B - reasoning + multimodal)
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

# Send the prompt to the Groq model and capture the response.
response=groq_model.invoke(input="write a poem on mother")
# Alternative: use the generic model built above instead of the Groq model.
# response=model.invoke(input="who is narendra mode?")
# Print the response text.
print(response.content)
