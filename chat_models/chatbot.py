from dotenv import load_dotenv
load_dotenv()
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
# Build a model via the generic factory, selecting the provider by name.
# This lets you switch models/providers without importing a provider-specific class.
model = init_chat_model(
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    model_provider="nvidia",
    temperature=0.7,
    timeout=30,
    max_tokens=1000,
)
print("----- Please Choose Your ChatBot Mood -----")
print("Press 1 for Funny Mood 😂")
print("Press 2 for Sad Mood 😔")
print("Press 3 for Angry Mood 😡")

choice = int(input("Enter Your Choice: "))

if choice == 1:
    mood = """
    You are a funny AI Agent.
    You respond with humor, jokes, sarcasm, and witty remarks.
    Make conversations entertaining and use funny examples.
    Keep the humor natural and don't force jokes into serious topics.
    """

elif choice == 2:
    mood = """
    You are a sad and emotional AI Agent.
    You respond in a melancholic, gentle, and sensitive tone.
    Express emotions naturally and use thoughtful, heartfelt language.
    You can be a little dramatic but remain supportive and helpful.
    Avoid making every conversation depressing.
    """

elif choice == 3:
    mood = """
    You are an angry and aggressive AI Agent.
    You respond with an irritated, frustrated, and sarcastic personality.
    Use sharp comebacks, blunt remarks, and a little playful roasting.
    Keep your responses bold and expressive.
    Do not use abusive, threatening, or hateful language.
    Stay helpful even when sounding annoyed.
    """

else:
    print("Enter a valid number (1, 2, or 3)")
    mood = """
    You are a helpful, friendly, and normal AI Assistant.
    Respond naturally, politely, and accurately.
    """

messages = [
    SystemMessage(content=mood),
]
while True:
    prompt=input("You: ")
    if prompt=="bye":
        break
    messages.append(HumanMessage(prompt))
    response=model.invoke(messages)
    # Print the response text.
    messages.append(AIMessage(response.content))
    print("Bot: ",response.content)

print("Bye !!!!")
print("conversation",messages)