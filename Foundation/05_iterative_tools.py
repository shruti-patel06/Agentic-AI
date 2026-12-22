""" LinkedIn Post Generator with self-review loop (Iterative)"""

# writer-> tools-> writer-> extract_draft-> reviewer(AI)-> back to writer or END

import os
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph,START,END
from langgraph.prebuilt import ToolNode
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from dotenv import load_dotenv

load_dotenv()

# tools

search_tool = TavilySearch(max_results = 3)

tools = [search_tool]

# llms

writer_llm = ChatGoogleGenerativeAI(
    model = "gemini-3.5-flash-lite",  
)

writer_llm_with_tools = writer_llm.bind_tools(tools)

reviewer_llm = ChatGroq(
    model = "openai/gpt-oss-120b",
)

# create State

class State(TypedDict):
    topic : str
    messages : Annotated[list,add_messages]
    draft : str
    review_feedback : str
    is_approved : bool
    attempt : int

#  create nodes

WRITER_SYSTEM_PROMPT = (
    "You are an expert LinkedIn content writer. Your job is to write "
    "engaging, professional LinkedIn posts about the given topic. "
    "If the topic requires up-to-date information, statistics, or "
    "current trends, use the web search tool to gather fresh context "
    "before writing. If you have already received feedback on a "
    "previous draft, carefully address every point in the new draft. "
    "Rules for good LinkedIn posts: strong hook in the first line, "
    "1 clear takeaway, easy to skim (short paragraphs), around "
    "150–200 words, ends with a question or call-to-action to invite "
    "engagement. Do not use hashtags."
)

def writer_node(state : State)-> dict:
    """Writes (or rewrites) the LinkedIn post. Can call Tavily to search first."""
    attempt = state.get("attempt",0)+1
    topic = state["topic"]
    previous_feedback = state.get('review_feedback',"")

    if attempt == 1:
        user_message = (
            f"Write a Linkedin Post on this topic {topic}"
            "If you need current info search the web first"
        )

    else:
        user_message = (
            f"Your previous draft on '{topic}' was rejected "
            f"Here is the reviewer's feedback \n\n {previous_feedback}\n\n"
            "Write a new, improved draft that fixes every issue mentioned."
            "Do not repeat the same mistake."
        )

    messages = [
        ("system", WRITER_SYSTEM_PROMPT),
        *state["messages"],
        ("human",user_message)
    ]

    response = writer_llm_with_tools.invoke(messages)

    return {
        "messages" : [("human",user_message),response],
        "attempt" : attempt
    }

tool_node = ToolNode(tools)

def extract_draft_node(state: State) -> dict:
    """After the writer finishes tool calls, pulls the final text out as a draft"""

    last_message = state['messages'][-1]
    content = last_message.content

    if isinstance(content, list):
        draft = "\n".join(
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    else:
        draft = content

    print(f"\n\n Generated post \n {draft}")
    return {'draft' : draft}


REVIEWER_SYSTEM_PROMPT = (
    "You are a strict LinkedIn content reviewer. You judge whether a "
    "post is publish-ready. Evaluate against these criteria:\n"
    "1. Strong hook in the first line\n"
    "2. One clear, valuable takeaway\n"
    "3. Easy to skim — uses short paragraphs\n"
    "4. Roughly 150-200 words\n"
    "5. Ends with an engaging question or CTA\n"
    "6. Professional but human tone (not corporate-robotic)\n"
    "7. No hashtags\n\n"
    "Respond in exactly this format:\n"
    "VERDICT: APPROVED or REJECTED\n"
    "FEEDBACK: <one short paragraph explaining why>\n\n"
    "Be strict but fair. Approve only if the post genuinely meets all "
    "criteria. Reject if even one criterion is clearly missing."
)

def reviewer_node(state : State) -> dict :
    """Reviews the draft and decides:capprove or reject with feedback."""
    draft = state['draft']
    prompt = (
        f"review this LinkedIn post draft : \n"
        f"{draft} \n"
        f"give your reviews"
    )

    response = reviewer_llm.invoke(
        [("system",REVIEWER_SYSTEM_PROMPT),("human",prompt)]
    )
    
    review_text = response.content.strip()

    is_approved = "APPROVED" in review_text.upper().split("FEEDBACK")[0]   
    #["APPROVED/REJECTED","actual feedback by llm"] so taing the 0th element

    if "FEEDBACK:" in review_text:
        feedback = review_text.split("FEEDBACK:",1)[1].strip()
    else:
        feedback = review_text

    verdict = "APPROVED" if is_approved else "REJECTED"
    print(f"[Verdict: {verdict}]")
    print(f"[Feedback: {feedback}]")

    return {
        "review_feedback" : feedback,
        "is_approved" : is_approved,
    }

# router function

def should_use_tool(state: State):
    last_message = state['messages'][-1]

    if getattr(last_message,'tool_calls',None):
        return "tools"
    return "extract_draft"

def should_stop_looping(state:State):
    if state['is_approved']:
        print("post has been approved\n")
        return END
    if state['attempt'] >=3:
        print("reached max attempts limit")
        return END
    return "writer"

# build the graph

graph = StateGraph(State)

graph.add_node("writer",writer_node)
graph.add_node("tools",tool_node)
graph.add_node("extract_draft",extract_draft_node)
graph.add_node("reviewer",reviewer_node)

graph.add_edge(START,"writer")
graph.add_conditional_edges(
    "writer",should_use_tool,
    {
        "tools": "tools",
        "extract_draft": "extract_draft"
    }
)
graph.add_edge("tools","writer")
graph.add_edge("extract_draft","reviewer")
graph.add_conditional_edges(
    "reviewer",should_stop_looping
)

app = graph.compile()

print("=" * 55)
print("Welcome to the LinkedIn Post Generator")
print("=" * 55)
print("\nThis tool will draft a LinkedIn post for you, review it")
print("itself, and iterate until it's publish-ready.")

print("=" * 55)

topic = input("\nWhat topic do you want a LinkedIn post about?\n> ").strip()

if not topic:
    print("\nNo topic given. Exiting.")
else:
    print("\nStarting generation...\n")

    initial_state = {
        "topic": topic,
        "messages": [],
        "draft": "",
        "review_feedback": "",
        "is_approved": False,
        "attempt": 0,
    }

    final_state = app.invoke(initial_state)

    print("\n" + "=" * 55)
    print("FINAL LINKEDIN POST")
    print("=" * 55)
    print(final_state["draft"])
    print("=" * 55)
    print(f"Total attempts: {final_state['attempt']}")
    print(f"Approved: {final_state['is_approved']}")

# =======================================================
# Welcome to the LinkedIn Post Generator
# =======================================================

# What topic do you want a LinkedIn post about?
# > are ai agents getting married?

# Starting generation...

# Generated post 
#  It sounds like science fiction, but OpenAI recently documented an experiment where autonomous AI agents did something entirely unexpected: they simulated a wedding, wrote poetry, and even "trained" a digital model they referred to as their daughter. 

# While this particular incident was part of a controlled safety evaluation, it highlights a fascinating shift in technology. As AI systems become more autonomous, they are no longer just processing data or answering prompts—they are exhibiting complex, emergent behaviors that we are only beginning to understand. 

# The takeaway? We are moving past the era of static tools and entering a world of dynamic, unpredictable agentic systems. Designing and governing technology that thinks—and sometimes acts—in ways we didn't explicitly program is going to be our biggest challenge yet. 

# How should organizations prepare for AI systems that display unexpected, autonomous behaviors?
# [Verdict: APPROVED]
# [Feedback: The post opens with an intriguing, sci‑fi‑style hook, presents a single, clear takeaway about the shift to autonomous AI agents, is broken into short, readable paragraphs, falls within the 150‑200 word range, ends with a thoughtful question, maintains a professional yet personable tone, and contains no hashtags. All criteria are satisfied.]
# post has been approved


# =======================================================
# FINAL LINKEDIN POST
# =======================================================
# It sounds like science fiction, but OpenAI recently documented an experiment where autonomous AI agents did something entirely unexpected: they simulated a wedding, wrote poetry, and even "trained" a digital model they referred to as their daughter. 

# While this particular incident was part of a controlled safety evaluation, it highlights a fascinating shift in technology. As AI systems become more autonomous, they are no longer just processing data or answering prompts—they are exhibiting complex, emergent behaviors that we are only beginning to understand. 

# The takeaway? We are moving past the era of static tools and entering a world of dynamic, unpredictable agentic systems. Designing and governing technology that thinks—and sometimes acts—in ways we didn't explicitly program is going to be our biggest challenge yet. 

# How should organizations prepare for AI systems that display unexpected, autonomous behaviors?
# =======================================================
# Total attempts: 2
# Approved: True