import dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from tavily import TavilyClient

dotenv.load_dotenv()
tavily = TavilyClient()


@tool
def search_tool(query: str) -> str:
    """
    Tool that searches over internet
    Args:
        query: The query to search for
    Returns:
        The search result
    """
    return tavily.search(query=query)


llm = ChatGroq(temperature=0, model="openai/gpt-oss-120b")
tools = [search_tool]
agent = create_agent(model=llm, tools=tools)


def main():
    print("Hello from langchain-course!")
    result = agent.invoke(
        {
            "messages": [
                HumanMessage(
                    content="Should I wear a coat while going out in Bath today?"
                )
            ]
        }
    )
    print(result)


if __name__ == "__main__":
    main()
