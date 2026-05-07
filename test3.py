from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt.tool_node import ToolNode, tools_condition
from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Annotated
from langchain_core.messages import BaseMessage,HumanMessage
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
import asyncio
load_dotenv()

model = ChatGroq(
    model = "openai/gpt-oss-120b"
)

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage],add_messages]

async def main():
    client = MultiServerMCPClient({
        "gmail-operations":
        {   
            'transport':'stdio',
            'command':'C:\\Users\\Asus\\OneDrive\\Desktop\\aiexploration\\project\\Scripts\\python.exe',
            'args':[
                'C:\\Users\\Asus\\OneDrive\\Desktop\\aiexploration\\main.py',
                 '--creds',
                'C:\\Users\\Asus\\OneDrive\\Desktop\\aiexploration\\credentials.json',
                '--token',
                'C:\\Users\\Asus\\OneDrive\\Desktop\\aiexploration\\token.json'
            ]

        },
    })

    async with client.session('gmail-operations') as session:
        mcp_tools = await load_mcp_tools(session=session)
        llm_with_tools = model.bind_tools(mcp_tools)
        def chat_node(state:ChatState):
            response = llm_with_tools.invoke(state['messages'][-1])
            return {'messages':[response]}
        tools = ToolNode(mcp_tools)

        graph = StateGraph(ChatState)
        checkpointer = MemorySaver()
        graph.add_node('chat_node',chat_node)
        graph.add_node('tools',tools)
        graph.add_edge(START,'chat_node')
        graph.add_conditional_edges('chat_node',tools_condition,{"tools": "tools", "__end__": END})
        graph.add_edge('tools','chat_node')
        workflow = graph.compile(checkpointer=checkpointer)
        
        config= {'configurable':{
            'thread_id':'65'
        }}
        while True:
            user_message = input('user:')
            if user_message.strip().lower() in ['exit','bye','quit']: 
                break
            result = await workflow.ainvoke({
                'messages':[HumanMessage(content=user_message)]
            },congif=config)
            print('ai',result['messages'][-1].content)

if __name__ == '__main__':
    asyncio.run(main())