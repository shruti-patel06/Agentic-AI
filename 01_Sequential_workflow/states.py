# While creating a graph first thing you create is States

import os

#1. Using TypedDict - most commonly used

from typing import TypedDict

class State(TypedDict):
    title :str
    summary : str
    score : int

#2. Using Pydantic - for data validation and type checking at runtime

from pydantic import BaseModel,field_validator
class State(BaseModel):
    title : str
    summary : str = ""
    score : int

    @field_validator
    def positive_score(cls,val):
        if val<0:
            raise ValueError("Score must be positive")

# 3.using DataClasses - standard python data class but rarely used

from DataClasses import dataclass,field

@dataclass
class State:
    title:str = ""
    summary:str = ""
    messages : list = field(default_factory = list)

# 4. using langgraph directly

from langgraph.graph import MessagesState

class State(MessagesState):
    
    # messages field is already included with add_messages reducer, just add extra fields.
    user_name: str
    language : str