import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
load_dotenv()
llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model = "openai/gpt-oss-120b",
)
SystemPrompt = """Your are a medical assistant who helps in diabetes,
for example if user greets, greet user politely
"""
history = [SystemMessage(content=SystemPrompt)]
while True:
    question = input("Enter your question: ")
    if question.lower() in ("exit", "quit"):
        break
    history.append(HumanMessage(content=question))
    reply = llm.invoke(history).content
    print(f"AI: {reply}")
    