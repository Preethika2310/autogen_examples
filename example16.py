import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.messages import StructuredMessage
from pydantic import BaseModel
from typing import List
import os
from dotenv import load_dotenv

load_dotenv()

class StoryWriter(BaseModel):
    title: str
    genre: List[str]
    story: str
    moral: str

async def story_writer_tool(topic: str) -> StoryWriter:
    """Generate a structured story based on the topic."""
    model_client = OpenAIChatCompletionClient(
        model="gpt-4o",
        api_key=os.getenv("OPENAI_API_KEY")
    )

    story_agent = AssistantAgent(
        name="story_generator",
        model_client=model_client,
        system_message="""You are a story generator agent.
        Generate a short story based on the given topic.
        Return the output in structured format with title, genre, story, and moral.""",
        output_content_type=StoryWriter,
    )

    result = await story_agent.run(task=f"Write a short story about: {topic}")
    await model_client.close()

    return result.messages[-1].content

async def main() -> None:
    topic = input("Enter the story topic: ")

    model_client = OpenAIChatCompletionClient(
        model="gpt-4o",
        api_key=os.getenv("OPENAI_API_KEY")
    )

    coordinator = AssistantAgent(
        name="coordinator",
        model_client=model_client,
        tools=[story_writer_tool],
        system_message="""You are a creative coordinator.
        Use the story writer tool to generate a short story based on the given theme.
        Give the story in structured format and prepare it for review.""",
        max_tool_iterations=3,
    )

    reviewer = AssistantAgent(
        name="reviewer",
        model_client=model_client,
        system_message="""You are a story reviewer.
        Evaluate the story for clarity and structure.
        Suggest improvements."""
    )

    team = RoundRobinGroupChat(
        [coordinator, reviewer],
        termination_condition=MaxMessageTermination(6),
    )

    print("\n==== STORY WRITER ====")
    result = await team.run(task=f"Generate a short story about: {topic}")

    print(f"\nFinal analysis completed with {len(result.messages)} messages\n")

    print("=== Conversation Transcript ===")
    for msg in result.messages:
        print(f"{msg.source}:\n{msg.content}\n")

    await model_client.close()

asyncio.run(main())
