import asyncio
from autogen_agentchat.agents import AssistantAgent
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
    topic = input("Enter the topic: ")
    print("\n=== STORY WRITER ===")

    story = await story_writer_tool(topic)

    print(f"==== Title ====:{story.title}")
    print(f"==== Genre ====:{', '.join(story.genre)}")
    print(f"==== Story ====:{story.story}")
    print(f"==== Moral ====:{story.moral}")

asyncio.run(main())
