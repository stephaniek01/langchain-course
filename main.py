import dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

dotenv.load_dotenv()

llm = ChatGroq(temperature=0, model="openai/gpt-oss-120b")

# seting a basic tavily search for less tokens for the LLM
tools = [
    TavilySearch(
        max_results=1,
        search_depth="basic",
    )
]
agent = create_agent(model=llm, tools=tools)


def main():
    print("Hello from langchain-course!")
    result = agent.invoke(
        {"messages": [HumanMessage(content="Temperature in degree celcius for Tokyo")]}
    )
    print(result)


if __name__ == "__main__":
    main()
