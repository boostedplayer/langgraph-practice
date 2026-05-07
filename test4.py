#*********************************model setup*****************************

from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()
model = ChatGroq(
    model = "llama-3.3-70b-versatile",
)

#********************************state setup*********************************

from langgraph.graph.message import add_messages
from typing import TypedDict,Annotated
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

class ChatState(TypedDict):
    messages:Annotated[list[BaseMessage],add_messages]

#*******************************MCPsetup*********************************

import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.graph import START,END,StateGraph
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt.tool_node import ToolNode, tools_condition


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
         'spotify' : 
        {
           "command": "C:\\Users\\Asus\\OneDrive\\Desktop\\aiexploration\\spotify-mcp\\spotify\\Scripts\\python.exe",
            "args": [
                "C:\\Users\\Asus\\OneDrive\\Desktop\\aiexploration\\spotify-mcp\\spotify.py"
            ],
            "transport": "stdio"
        }
    })

    async with client.session("gmail-operations") as gmail_session, \
           client.session("spotify") as spotify_session:
        gmail_tools = await load_mcp_tools(session=gmail_session)
        spotify_tools = await load_mcp_tools(session=spotify_session)
        for t in spotify_tools:
            print("SPOTIFY TOOL:", t.name, t.args)
        mcp_tools = gmail_tools+spotify_tools
        llm_with_tools = model.bind_tools(mcp_tools)

#************************************************graph setup***************************************************

        def chat_node(state:ChatState):
            res = llm_with_tools.invoke(state['messages'])
            #it expects a list of message, not one message in case of human message
            return {'messages':[res]}

        tools = ToolNode(mcp_tools)

        graph = StateGraph(ChatState)
        checkpointer = MemorySaver()

        graph.add_node('chat_node',chat_node)
        graph.add_node('tools',tools)
        graph.add_edge(START,'chat_node')
        graph.add_conditional_edges('chat_node',tools_condition,["tools", END])
        graph.add_edge('tools','chat_node')
        workflow = graph.compile(checkpointer=checkpointer)

        config = {'configurable':{
            'thread_id':'98'
        }}

        while True:
            user_message = input("user:")
            if user_message.strip().lower() in ['exit','bye','quit']:
                break
            res =await workflow.ainvoke({
                'messages': [HumanMessage(content=user_message)]
            },config=config)
            print('ai:',res['messages'][-1].content)


if __name__ == "__main__":
    asyncio.run(main())