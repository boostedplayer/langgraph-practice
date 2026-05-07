from typing import Annotated, TypedDict
import asyncio
from dotenv import load_dotenv

from langchain_core.messages import BaseMessage, AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b")

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

client = MultiServerMCPClient(
    {
        "Gmail Operations": {
            "transport": "streamable_http",
            "url": "http://127.0.0.1:8004/mcp",
        },
    }
)

async def build_workflow():
    async with client.session("Gmail Operations") as session:
        gmail_tools = await load_mcp_tools(session, server_name="Gmail Operations")

    llm_with_tools = model.bind_tools(gmail_tools)
    tool_node = ToolNode(gmail_tools)

    def chat_node(state: ChatState):
        system = SystemMessage(
            content=(
                "You are a helpful assistant. You have access to Gmail tools exposed via MCP: "
                f"{[t.name for t in gmail_tools]}. "
                "Use them when the user asks to read, list, or send emails. "
                "Otherwise, just chat normally."
            )
        )
        messages = [system, *state["messages"]]
        resp = llm_with_tools.invoke(messages)
        return {"messages": [resp]}

    graph = StateGraph(ChatState)
    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "chat_node")
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")

    return graph.compile(checkpointer=MemorySaver())

async def chat_loop():
    config = {"configurable": {"thread_id": "55"}}
    state: dict = {"messages": []}

    while True:
        user = input("You: ")
        state["messages"].append(HumanMessage(content=user))

        # Build fresh workflow (== fresh MCP session/tools) each turn
        workflow = await build_workflow()

        result = await workflow.ainvoke(state, config=config)
        last = result["messages"][-1]
        print("AI:", last.content)
        state = result


if __name__ == "__main__":
    asyncio.run(chat_loop())
