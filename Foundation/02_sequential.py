#  A sequential AI content generation pipeline that refines raw text through editing, scriptwriting, and Hinglish conversion stages to produce an engaging final script.


import os

# 1. Create State first
from typing import TypedDict

class pipeline_state(TypedDict):
    user_input :str
    edited_text : str
    script_text : str
    final_output : str

# 2.Edit the Text

from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

llm = ChatGroq(model = "qwen/qwen3.8-27b", temperature = 0.9)


def editor_node(state : pipeline_state)-> dict:
    """Stage-1 : Cleans up Grammar,removes typos and refines tone"""
    prompt =(
        "You are an expert CopyEditor. Clean up the following Raw Text.Fix any Grammatical Errors,spelling mistakes and smooth out the transition flowwhile keeping the core message intact. Return only edited text.\n\n"
        f"Text:\n{state['user_input']}"
    )

    response = llm.invoke(prompt)
    return {"edited text": response.content.strip()}



def script_writer_node(state: pipeline_state)->dict:
    """Stage-2 : Formats the clean text into an engaging video script style"""
    print("\n---[Stage-2] Executing Scriptwrtiter Node ---")

    prompt = (
        "You are a charismatic Youtube content creator. Take this edited text and transform it into a highly engaging, punchy, controversial video script hook. Make it sound like a real person speaking passionately. Return only the script content\n\n"
    )
    
    response = llm.invoke(prompt)
    return {"script_text":response.content.strip()}
    
def translator_node(state:pipeline_state)-> dict:
    """Stage-3: Translates the script into natural flowing Hinglish"""
    print("\n---[Stage-3] Executing Hinglish Translator node ---")

    prompt = (
        "You are an expert content localizer for the Indian market. Take the following script and convert it into natural, flowing 'Hinglish'. Do not simply translate it sentence-by-sentence or repeat information. Alternating comfortably between Hindi and English phrases just like an intellectual tech educator would speak naturally on a live stream. Keep the energy high and return only the Hinglish text.\n\n"
        f"Script:\n{state['script_text']}"
    )

    response = llm.invoke(prompt)
    return {"final_output": response.content.strip()}

# State and nodes are done
# Next, create a graph by connecting these nodes using edges

from langgraph.graph import StateGraph, START, END

# create the graph
graph = StateGraph(pipeline_state)

# add nodes to the graph - (name of the node, function)

graph.add_node("editor",editor_node)
graph.add_node("script_writer",script_writer_node)
graph.add_node("translator",translator_node)

# add edges (sequential - one after another)

graph.add_edge(START,"editor")
graph.add_edge("editor","script_writer")
graph.add_edge("script_writer","translator")
graph.add_edge("translator",END)

# compile the graph 

app = graph.compile()

result = app.invoke({
    "user_input" : "AI Agents are the future of Tech, they can think, plan, and act on their own. Langgraph helps you build these agents with proper control and memory."
})

# output 

print(result['final_output'])