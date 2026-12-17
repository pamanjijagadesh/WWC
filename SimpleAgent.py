import json
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
load_dotenv()
def save_json(chat_history):
    with open("chat_history.json", "w") as file:
        json.dump(chat_history, file, indent=4)
def classify_question(question):
    question = question.lower()
    math_keywords = [
        "add", "subtract", "sum", "multiply", "product", "divide"
    ]
    weather_keywords = [
        "weather", "temperature", "sunny", "rain", "cold", "hot"
    ]

    datetime_keywords = [
        "date", "time", "year", "month"
    ]
    greet = [
        'hi', 'hola',"hey", "hii", 'heyy', 'oye'
    ]
    general_keywords = [
        "thankyou", "your name"
    ]
    if any(word in question for word in math_keywords):
         return "math"
    elif any(word in question for word in datetime_keywords):
         return "date"
    elif any(word in greet for word in greet):
        return "greet"
    elif any(word in question for word in general_keywords):
        return "greetings"
    else:
        return "unknown"

def math_agent(question):
    math_llm = ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model = "openai/gpt-oss-120b",
    )
    return math_llm.invoke(question).content

def greetAgent(txt):
    txt = txt.lower()
    if "hello" in txt:
        return "hey"
    elif "hola" in txt:
        return "oyee"
    elif "oye" in txt:
        return "WHatsuuppp"
    elif "hi" in txt or "hii" in txt:
        return "hi, what can i do for you?"
    elif "heyy" in txt or "hey" in txt:
        return "Heyy, how are you doing? any tasks for me"
    else:
        return "Hi user, what can i do today"

chat_history = {
    "HumanMessage": [],
    "AIMessage": []
}

while True:
    print("Welcome to Simple Chatbot")
    user_question = input("You: ")
    user_question = user_question.lower()
    chat_history["HumanMessage"].append(user_question)
    if user_question in ("quit", "exit"):
        save_json(chat_history)
        break
    else:
        classify = classify_question(user_question)
        output = ""
        if classify == "math":
            output = math_agent(user_question)
        elif classify == "greet":
            output = greetAgent(user_question)
        chat_history["AIMessage"].append(output)
        print(f"AI: answer for your question {user_question} is {output}")

    