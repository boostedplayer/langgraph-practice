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
import requests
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

search_tool = DuckDuckGoSearchRun(region = 'us-en') #prebuilt tool

@tool #has to use this decorator to make fn a custom tool
def calculator(first_num:float,second_num:float,operation:str)->dict:
    """
    perform a bsic arithmetic operation on two number supported operations: add, sub, mul,div
    """
    #this helps llm in terms of kya krna h
    try:
        if operation == 'add':
            result = first_num + second_num
        elif operation == "sub":
            result = first_num-second_num
        elif operation == 'mul':
            result = first_num*second_num
        elif operation == 'div':
            if second_num == 0:
                return {'error':'division by zero is not allowed'}
            result = first_num/second_num
        else:
            return{'error':f"unsupported operation'{operation}'"}
        
        return{'first_num':first_num,"second_num":second_num,"operation":operation,"result":result}
    except Exception as e:
        return {"error":str(e)}
    
@tool 
def get_stock_price(symbol:str)->dict:
    """
        fetch latest stock price for a given symbol (eg, 'AAPL','TSLA')
        using aplha vantage with api key in the URL.
    """
    url ="https://www.alphavantage.co/query?function=GLOBAL_QUOTE&symbol={symbol}&apikey=UIBFI43R2ADDB0UR"
    r = requests.get(url)
    return r.json()

tools = [get_stock_price, search_tool,calculator]  
#MAKING LLM AWARE OF TOOLS BY BINDING THEM

llm_with_tools = model.bind_tools(tools)
from langgraph.graph.message import add_messages #add messages works as reducer / which adds up

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage],add_messages] #base message includes all type of messages like ai human system

def chat_node(state: ChatState):
    messages = state['messages']
    response = llm_with_tools.invoke(messages)
    return {'messages':[response]}
tool_node = ToolNode(tools)

graph = StateGraph(ChatState)
checkpointer = SqliteSaver(conn=connection)

graph.add_node("chat_node",chat_node)
graph.add_node("tools",tool_node)
graph.add_edge(START,"chat_node")
graph.add_conditional_edges('chat_node',tools_condition)
graph.add_edge('tools','chat_node')

workflow = graph.compile(checkpointer=checkpointer)



"""
CONFIG = {
    'configurable':{
        'thread_id':'1'
    }
}
res1 = workflow.invoke(
                {
               'messages': [HumanMessage(content="hey im sarthak")]
                },
                config=CONFIG
                )
print(res1)"""

#if it was in memory as we have reload the program so data stored in ram will be gone
#but in case of sqlite,it stays in db only.

"""res2 = workflow.invoke(
                {
               'messages': [HumanMessage(content="whats my name")]
                },
                config=CONFIG
                )
print(res2)"""
#returned my name. and gave showed message in return

'''CONFIG2 = {
    'configurable':{
        'thread_id':'2'
    }
}
res3 = workflow.invoke(
                {
               'messages': [HumanMessage(content="hello my name is rahul")]
                },
                config=CONFIG
                )
print(res3)'''
#it will treat it as a new thread, and will store its message against new thread
#we can extract these messages by thread id


#returns a generator object
#which contains total number of checkpoint
#ya kisi bhee ek thread mai kitne checkpoint 
def retrieve_all_threads():
    unique_threads = set()
    x = checkpointer.list(None)
    for checkpoints in x:
        print(checkpoints.config['configurable']['thread_id'])
        unique_threads.add(checkpoints.config['configurable']['thread_id'])
    #this will give thread id in respect to every checkpoint
    return list(unique_threads)


