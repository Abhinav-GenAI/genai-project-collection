import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent, AgentType
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.tools.wikipedia.tool import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

load_dotenv()

def main():
    # 1. Initialize LLM
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # 2. Define Tools
    search = DuckDuckGoSearchRun()
    wiki_api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=500)
    wiki = WikipediaQueryRun(api_wrapper=wiki_api_wrapper)

    tools = [
        Tool(
            name="Search",
            func=search.run,
            description="Useful for when you need to answer questions about current events."
        ),
        Tool(
            name="Wikipedia",
            func=wiki.run,
            description="Useful for searching background information on a topic."
        )
    ]

    # 3. Initialize Agent
    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True
    )

    # 4. Run Agent
    query = "Who won the FIFA World Cup 2022 and how many goals did they score in the final?"
    # agent.invoke(query)
    print(f"Agent ready. Example query: {query}")

if __name__ == "__main__":
    from langchain.schema import AgentAction, AgentFinish
    from langchain.tools import Tool
    main()
