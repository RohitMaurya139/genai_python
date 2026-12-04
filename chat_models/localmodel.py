# Import the chat wrapper and the local Hugging Face pipeline integration.
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

# Build a text-generation pipeline from a locally downloaded Hugging Face model.
# pipeline_kwargs controls generation behaviour:
#   max_new_tokens      -> cap on how many tokens the model may generate
#   do_sample=False     -> use greedy (deterministic) decoding
#   repetition_penalty  -> discourage the model from repeating itself
llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen3-0.6B",
    task="text-generation",
    pipeline_kwargs=dict(
        max_new_tokens=512,
        do_sample=False,
        repetition_penalty=1.03,
    ),
)

# Wrap the raw pipeline in a chat interface so it can accept chat-style messages.
chat_model = ChatHuggingFace(llm=llm)

# Send a prompt to the model.
# skip_prompt=True tells the integration not to echo the prompt back in the output.
response = chat_model.invoke("What is AI Developer", skip_prompt=True)

# Qwen3 may emit reasoning inside <think>...</think> tags.
# Split on the closing tag and keep only the final answer, trimmed of whitespace.
print(response.content.split("</think>")[-1].strip())
