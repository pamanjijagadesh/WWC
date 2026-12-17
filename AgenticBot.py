import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
import numpy as np
import pandas as pd
from langgraph.graph import START, END, StateGraph, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool
load_dotenv()

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model = "openai/gpt-oss-120b",
    temperature = 0.2
)

df = pd.read_csv("StudentsDataSet.csv")

def show(result):
    """Convert a table of students into text"""
    if result.empty:
        return "No Students found."
    return result.to_string(index=False)

@tool
def search_students(
    name: str = "",
    gender: str = "",
    min_percentage: float = 0,
    max_percentage: float = 100
) -> str:
    """
    Search students. All imputs are optional.
    name: Part of the student's name
    gender: Male or Female
    min_percentage: Minimum attendence percentage
    max_percentage: Maximum attendence percentage
    """
    print("--------------Search student is called---------------")
    result = df[df["Name"].str.contains(name, case=False)]
    if gender != "":
        result = result[result["Gender"] == gender]

    result = result[result["Attendence Percentage"] >= min_percentage]
    result = result[result["Attendence Percentage"] <= max_percentage]
    return show(result)

@tool
def get_student(uid: str) -> str:
    """
    Get the details of one student.
    uide: Student ID
    """
    print(f"------student agent is called-------")
    return show(df[df["UID"] == uid])

SystemPrompt = """
You are an attence helping system, which helps on student data
having columns, like 'UID', 'Name', 'Gender', 'Total Classes', 'Attended Classes',
'Absent Classes', 'Attendence Percentage', 'Is Debarred'
Here:
UID: student id
name: name of the student
gender: male or female
Total Classes: Number of classes attended by the student
"""
tools = [search_students, get_student]

llm_with_tools = llm.bind_tools(tools)
def chatbot(state: MessagesState):
    system_message = SystemPrompt
    response = llm_with_tools.invoke([system_message] + state["messages"])
    return {"messages": [response]}

graph = StateGraph(MessagesState)
graph.add_node("chatbot", chatbot)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "chatbot")
graph.add_conditional_edges("chatbot", tools_condition)
graph.add_edge("tools", "chatbot")
app = graph.compile()

def start_chatbot():
    print("============STUDENT CHATBOT==============")
    while True:
        question = input("You: ")
        if question.lower() in ("quit", "exit"):
            break
        result = app.invoke({"messages": [HumanMessage(content=question)]})
        answer = result["messages"][-1].content
        print(f"AI: {answer}")

start_chatbot()