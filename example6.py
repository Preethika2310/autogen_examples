#content writer
import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient
import os
from dotenv import load_dotenv

load_dotenv()

async def main():
    model_client = OpenAIChatCompletionClient(
        model="gpt-4o",
        api_key=os.getenv("OPENAI_API_KEY")
    )

    agent = AssistantAgent(
        name="Content",
        model_client=model_client,
        system_message="You're a content generator assistant. "
                       "Only respond to valid topics." \
                       " If the input is irrelevant, " \
                       "reply with 'Invalid topic'.",
        model_client_stream=True,
    )

    topic = input("Enter topic: ").strip()
    if not topic or topic.isdigit():
        print("Invalid topic")
    else:
        response = agent.run_stream(task=f"Write a short article or summary on: {topic}")
        await Console(response)

    await model_client.close()

asyncio.run(main())
