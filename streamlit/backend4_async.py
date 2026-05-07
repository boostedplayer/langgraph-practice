from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage,HumanMessage
from langchain_groq import ChatGroq
#persistance ke liye hota haii #in ram hoti h saving
from langgraph.checkpoint.sqlite import SqliteSaver
import os
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
import requests, asyncio
from dotenv import load_dotenv
import sqlite3

load_dotenv()
connection = sqlite3.connect(database='chatbot.db',check_same_thread=False)
#yehi file banadega db ki
#sqlite works for single thread, as we gonna have multiple threads so we have to keep it false otherwise it will give error
#this means we will use same database with different different threads.
api_key = os.getenv('GROQ_API_KEY')
model = ChatGroq(
    model = "openai/gpt-oss-120b",
    temperature=1.0,
    max_tokens = 1000,
    api_key=api_key
)
#-----------------------tools--------------------------


# @tool #has to use this decorator to make fn a custom tool
# def calculator(first_num:float,second_num:float,operation:str)->dict:
#     """
#     perform a bsic arithmetic operation on two number supported operations: add, sub, mul,div
#     """
#     #this helps llm in terms of kya krna h
#     try:
#         if operation == 'add':
#             result = first_num + second_num
#         elif operation == "sub":
#             result = first_num-second_num
#         elif operation == 'mul':
#             result = first_num*second_num
#         elif operation == 'div':
#             if second_num == 0:
#                 return {'error':'division by zero is not allowed'}
#             result = first_num/second_num
#         else:
#             return{'error':f"unsupported operation'{operation}'"}
        
#         return{'first_num':first_num,"second_num":second_num,"operation":operation,"result":result}
#     except Exception as e:
#         return {"error":str(e)}

# ---- ---------will replace this with mcp client ---------
# mcp works only in async mode 
#so we have to convert this code into async first


    


tools = [calculator]  
#MAKING LLM AWARE OF TOOLS BY BINDING THEM

llm_with_tools = model.bind_tools(tools)
from langgraph.graph.message import add_messages #add messages works as reducer / which adds up

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage],add_messages] #base message includes all type of messages like ai human system


def build_graph():
    async def chat_node(state: ChatState):#to make async
        messages = state['messages']
        response = await llm_with_tools.ainvoke(messages) #to make async
        return {'messages':[response]}
    tool_node = ToolNode(tools)#phele se hee async hota h

    graph = StateGraph(ChatState)
    checkpointer = SqliteSaver(conn=connection)

    graph.add_node("chat_node",chat_node)
    graph.add_node("tools",tool_node)
    graph.add_edge(START,"chat_node")
    graph.add_conditional_edges('chat_node',tools_condition)
    graph.add_edge('tools','chat_node')

    workflow = graph.compile(checkpointer=checkpointer)
    return workflow

async def main():
    
    chatbot = build_graph()
    result = await chatbot.ainvoke({
        "messages": HumanMessage(content="what is product of 1234 and 2334")
    })
    print(result['messages'][-1].content)


if __name__ == '__main__':
    asyncio.run(main())


def retrieve_all_threads():
    unique_threads = set()
    x = checkpointer.list(None)
    for checkpoints in x:
        print(checkpoints.config['configurable']['thread_id'])
        unique_threads.add(checkpoints.config['configurable']['thread_id'])
    #this will give thread id in respect to every checkpoint
    return list(unique_threads)


