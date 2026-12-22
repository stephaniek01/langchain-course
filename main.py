import dotenv

from typing import List
from langchain.agents.structured_output import ToolStrategy
from pydantic import BaseModel, Field

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

dotenv.load_dotenv()

llm = ChatGroq(temperature=0, model="openai/gpt-oss-120b")

class Source(BaseModel):
    """Schema for a source used by the agent"""
    url:str = Field(description="The URL of the source")

class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources"""
    answer:str = Field(description="The agent's answer to the query")
    url:List[Source] = Field(default_factory=list, description="List of sources used to generate the answer")

# gpt-oss on Groq calls tools with snake_case names. The registered tool name
# has to match, or Groq rejects the call as an unknown tool.
AgentResponse.__name__ = "agent_response"

# seting a basic tavily search for less tokens for the LLM
tools = [
    TavilySearch(
        max_results=1,
        search_depth="basic",
    )
]
agent = create_agent(model=llm, tools=tools, response_format=ToolStrategy(AgentResponse))


def main():
    print("Hello from langchain-course!")
    result = agent.invoke(
        {"messages": [HumanMessage(content="Temperature in degree celcius for Tokyo")]}
    )
    print(result)


if __name__ == "__main__":
    main()
