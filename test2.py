from typing import Annotated, TypedDict
import asyncio #to ensure python i/o ke time pr free na rhe
from dotenv import load_dotenv

from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START,END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_mcp_adapters.client import MultiServerMCPClient


load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b")

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

async def mcp_conn():
    client = MultiServerMCPClient({
     "gmail-operations": {
      "command": "C:\\Users\\Asus\\OneDrive\\Desktop\\aiexploration\\project\\Scripts\\python.exe",
      "args": [
        "C:\\Users\\Asus\\OneDrive\\Desktop\\aiexploration\\main.py",
        "--creds",
        "C:\\Users\\Asus\\OneDrive\\Desktop\\aiexploration\\credentials.json",
        "--token",
        "C:\\Users\\Asus\\OneDrive\\Desktop\\aiexploration\\token.json"
      ],
      "env": {},
      "transport": "stdio",
      "cwd": "C:\\Users\\Asus\\OneDrive\\Desktop\\aiexploration",
    }
    })
    tools = await client.get_tools()
    return tools

async def main():
    mcp_tools = await mcp_conn()

    chat_model = ChatGroq(model="openai/gpt-oss-120b")
    llm_with_tools = chat_model.bind_tools(mcp_tools)

    def chat_node(state: ChatState):
        response = llm_with_tools.invoke(state["messages"])
        return {"messages": [response]}

    tools = ToolNode(mcp_tools)  # ToolNode can run async tools

    graph = StateGraph(ChatState)
    checkpointer = MemorySaver()

    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", tools)

    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges(
        "chat_node",
        tools_condition,
        {"tools": "tools", "__end__": END},
    )
    graph.add_edge("tools", "chat_node")

    workflow = graph.compile(checkpointer=checkpointer)

    config = {"configurable": {"thread_id": "3"}}

    while True:
        user_message = input("user: ")
        if user_message.strip().lower() in ["exit", "quit", "bye"]:
            break

        result = await workflow.ainvoke(
            {"messages": [HumanMessage(content=user_message)]},
            config=config,
        )
        print("ai:", result["messages"][-1].content)

if __name__ == "__main__":
    asyncio.run(main())