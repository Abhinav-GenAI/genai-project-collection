# Project 02: AI Agents in LangChain

## Overview
Building autonomous **AI Agents** that can use external tools (Search, Calculators, etc.) to solve complex, multi-step tasks.

## Key Features
- **Tool Binding**: Connect LLMs to various Python functions and APIs.
- **ReAct Logic**: Implements the "Reasoning and Acting" loop.
- **Multi-step Reasoning**: Dynamically decides which tool to use next based on the task progress.

## Tech Stack
- **Framework**: LangChain
- **LLM**: GPT-4o / Claude 3.5 Sonnet
- **Tools**: DuckDuckGo Search, Wikipedia API, Custom Python Tools

## Implementation
```python
from langchain.agents import initialize_agent, Tool
from langchain.agents import AgentType

# Example Agent initialization
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)
```
