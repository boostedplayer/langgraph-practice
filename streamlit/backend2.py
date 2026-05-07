from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage,HumanMessage
from langchain_groq import ChatGroq
#persistance ke liye hota haii #in ram hoti h saving
from langgraph.checkpoint.sqlite import SqliteSaver
import os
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
from langgraph.graph.message import add_messages #add messages works as reducer / which adds up

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage],add_messages] #base message includes all type of messages like ai human system

def chat_node(state: ChatState):
    messages = state['messages']
    response = model.invoke(messages)
    return {'messages':[response]}

graph = StateGraph(ChatState)
checkpointer = SqliteSaver(conn=connection)
graph.add_node('chat_node',chat_node)
graph.add_edge(START,'chat_node')
graph.add_edge('chat_node',END)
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


