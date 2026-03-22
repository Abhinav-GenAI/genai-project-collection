# Project 03: LangGraph ChatBot

## Overview
Implementing a stateful, cyclical chatbot using **LangGraph**. Unlike linear chains, LangGraph allows for complex loops and persistence in AI workflows.

## Key Features
- **State Management**: Keeps track of conversation history and internal variables.
- **Cyclical Flows**: Supports error handling and feedback loops.
- **Human-in-the-loop**: Easy integration for human approval steps.

## Tech Stack
- **Framework**: LangGraph / LangChain
- **Persistence**: SQLite (Local Checkpoint)
- **Visualization**: Mermaid graphs for workflow mapping.

## Why LangGraph?
LangGraph is ideal for agents that need to iterate on a task multiple times before returning a result, or for chatbots that require complex branching logic.
