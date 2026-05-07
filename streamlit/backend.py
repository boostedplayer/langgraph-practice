from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage,HumanMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver #persistance ke liye hota haii
import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv('GROQ_API_KEY')
model = ChatGroq(
    model = "openai/gpt-oss-120b",
    temperature=1.0,
    max_tokens = 1000,
    api_key=api_key
)
from langgraph.graph.message import add_messages #add messages works as reducer / which adds up

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage],add_messages] #base message includes all type of messages like ai human system

def chat_node(state: ChatState):
    messages = state['messages']
    response = model.invoke(messages)
    return {'messages':[response]}

graph = StateGraph(ChatState)
checkpointer = MemorySaver()
graph.add_node('chat_node',chat_node)
graph.add_edge(START,'chat_node')
graph.add_edge('chat_node',END)
workflow = graph.compile(checkpointer=checkpointer)


#this stream object contains metadata and message chunk