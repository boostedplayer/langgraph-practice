# backend_5_mcp.py

from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool, BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from dotenv import load_dotenv
import requests
import asyncio
import threading

load_dotenv()

# -------------------
# 0. Global singletons
# -------------------
_ASYNC_LOOP: asyncio.AbstractEventLoop | None = None
_ASYNC_THREAD: threading.Thread | None = None
checkpointer: AsyncSqliteSaver | None = None


def _ensure_async_loop():
    global _ASYNC_LOOP, _ASYNC_THREAD
    if _ASYNC_LOOP is None:
        _ASYNC_LOOP = asyncio.new_event_loop()
        _ASYNC_THREAD = threading.Thread(
            target=_ASYNC_LOOP.run_forever, daemon=True
        )
        _ASYNC_THREAD.start()


def _submit_async(coro):
    _ensure_async_loop()
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP)


def run_async(coro):
    return _submit_async(coro).result()


def submit_async_task(coro):
    return _submit_async(coro)


# -------------------
# 1. LLM
# -------------------
llm = ChatGroq(model="openai/gpt-oss-120b")


# -------------------
# 2. Tools
# -------------------
search_tool = DuckDuckGoSearchRun(region="us-en")


@tool
def get_stock_price(symbol: str) -> dict:
    """Fetch latest stock price for a given stock symbol and return raw JSON."""
    url = (
        "https://www.alphavantage.co/query"
        f"?function=GLOBAL_QUOTE&symbol={symbol}&apikey=UIBFI43R2ADDB0UR"
    )
    r = requests.get(url)
    return r.json()


client = MultiServerMCPClient(
    {
        "arith": {
            "transport": "streamable_http",
            "url": "http://127.0.0.1:80/mcp",
        },
        "expense": {
            "transport": "streamable_http",
            "url": "http://127.0.0.1:81/mcp",
        },
    }
)


def load_mcp_tools() -> list[BaseTool]:
    try:
        return run_async(client.get_tools())
    except Exception:
        return []


mcp_tools = load_mcp_tools()
tools = [search_tool, get_stock_price, *mcp_tools]
llm_with_tools = llm.bind_tools(tools) if tools else llm


# -------------------
# 3. State
# -------------------
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# -------------------
# 4. Nodes
# -------------------
async def chat_node(state: ChatState):
    messages = state["messages"]
    response = await llm_with_tools.ainvoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(tools) if tools else None


# -------------------
# 5. Checkpointer init (use async with)
# -------------------
async def _init_checkpointer():
    async with AsyncSqliteSaver.from_conn_string("chatbot.db") as saver:
        # Create a long-lived saver by copying internal state
        # Easiest: just return the saver and DON'T close it here:
        return saver
    # Note: because from_conn_string is an async context manager that yields AsyncSqliteSaver,
    # we use async with to get the saver object.[web:115][web:116]


def _ensure_checkpointer():
    global checkpointer
    if checkpointer is None:
        checkpointer = run_async(_init_checkpointer())
    return checkpointer


_ensure_async_loop()
_ensure_checkpointer()


# -------------------
# 6. Graph
# -------------------
graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")

if tool_node:
    graph.add_node("tools", tool_node)
    graph.add_conditional_edges("chat_node", tools_condition)
    graph.add_edge("tools", "chat_node")
else:
    graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)


# -------------------
# 7. Helper
# -------------------
async def _alist_threads():
    all_threads = set()
    async for checkpoint in checkpointer.alist(None):
        tid = checkpoint.config.get("configurable", {}).get("thread_id")
        if tid:
            all_threads.add(tid)
    return list(all_threads)


def retrieve_all_threads():
    return run_async(_alist_threads())
