import os
from dotenv import load_dotenv
import numpy as np
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool

load_dotenv()

llm = ChatGroq(
    api_key = os.getenv("GROQ_API_KEY"),
    model = "openai/gpt-oss-120b",
    temperature = 0
)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

ml_store = InMemoryVectorStore.load("vectors/machine_learning.json", embeddings)
python_store = InMemoryVectorStore.load("vectors/Python.json", embeddings)
viz_store = InMemoryVectorStore.load("vectors/data_visualization.json", embeddings)

def search(store, query):

    # Find the 3 chunks closest to the question
    results = store.similarity_search(query, k=3)
    return "\n\n".join(doc.page_content for doc in results)

@tool
def machine_learning_tool(query: str) -> str:
    """Answers questions about machine learning."""
    return search(ml_store, query)

@tool
def data_visualization_tool(query: str) -> str:
    """Answers questions about machine learning."""
    return search(viz_store, query)

@tool
def python_tool(query: str) -> str:
    """Answers questions about machine learning."""
    result = search(python_store, query)
    print(f"Python tool result: {result}")
    return result

tools = [machine_learning_tool, data_visualization_tool, python_tool]

llm_with_tools = llm.bind_tools(tools)

def agent(state: MessagesState):
    instruction = SystemMessage(content=(
        "Use the tools to answer subject questions. "
        "Answer only from the tool results. "
        "If the answer is not there, say you don't know. "
        "Reply to greetings directly. "
        "Write in plain text without Markdown."
    ))

    response = llm_with_tools.invoke([instruction] + state["messages"])
    return {"messages": [response]}

graph = StateGraph(MessagesState)
graph.add_node("agent", agent)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "agent")                      # start with the agent
graph.add_conditional_edges("agent", tools_condition)  # use a tool, or finish
graph.add_edge("tools", "agent")                    # send result back
app = graph.compile()

def ask(question):
    # Run the graph
    result = app.invoke({"messages": [HumanMessage(content=question)]})
    # Find which tools were used
    used = [msg.name for msg in result["messages"] if msg.type == "tool"]
    tool_used = ", ".join(used) or "no tool"
    answer = result["messages"][-1].content
    return tool_used, answer

def chatbot():
    print("\nWELCOME TO MULTI-AI AGENT BOT")
    print("Ask about Machine Learning, Python or Data Visualization.")
    print("Type 'exit' to stop.")
    while True:
        question = input("\nYou: ")
        if question.lower() == "exit":
            print("\nChatbot: Goodbye! Have a nice day.")
            break
        tool_used, answer = ask(question)
        print("\n[Tool used:", tool_used, "]")
        print("\nChatbot:", answer)
        # save_chat(question, tool_used, answer)
        
if __name__ == "__main__":
    chatbot()

