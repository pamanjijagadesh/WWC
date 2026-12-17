import json
import os
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal
load_dotenv()

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model = "openai/gpt-oss-120b"
)

class Classifier(BaseModel):
    agent: Literal["math", "greet", "other"] = Field(
        description="Select the most suitable agent for the user's query"
    )

def query_classifier(question):
    SystemPrompt = """
You are a query cassification agent, your responsibility is 
to identify the agents which is most suitable for user question
You have three agents, 1. math 2. greet and 3. other
For example:
If user question contains mathematics related the respond only with word "math"
If user question contains wishes or greeting then respond only with word "greet"
If any thing else respond only with word "other"
"""
    query_llm = llm.with_structured_output(Classifier)
    messages = [SystemMessage(content=SystemPrompt),
                HumanMessage(content=question)]
    response = query_llm.invoke(messages)
    return response.agent

# response = query_classifier("HI how are you")
# print(response)

def math_agent(question):
    response = llm.invoke(question)
    return response.content

def greet_agent(question):
    response = llm.invoke(question)
    return response.content

def other_agent(question):
    response = llm.invoke(question)
    return response.content

# response = query_classifier("HI how are you")
# print(response)

print("-------------Welcome to AI Chatbot------------")
while True:
    user_query = input("Enter Your Query: ")
    if user_query in ("exit", "quit"):
        break
    classifier = query_classifier(user_query)
    print(f"classifier {classifier}")
    if classifier == "math":
        output = math_agent(user_query)
    elif classifier == "greet":
        output = greet_agent(user_query)
    else:
        output = other_agent(user_query)
    print("-----------------AI Respones--------------")
    print(output)