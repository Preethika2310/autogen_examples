#reviewer agent , one agent should generate content and other should review 
import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.ui import Console
import os
from dotenv import load_dotenv

load_dotenv()

async def main():
    model_client = OpenAIChatCompletionClient(
        model="gpt-4o",
        api_key=os.getenv("OPENAI_API_KEY")
    )

    #generator
    generator_agent = AssistantAgent(
        name="Generator",
        model_client=model_client,
        system_message="You are a content generator. " \
        "Write clear, engaging, and informative content on any topic provided.",
        model_client_stream=True,
    )
    
    #reviewing agent
    reviewer_agent= AssistantAgent(
        name="Reviewer",
        model_client=model_client,
        system_message="You are a content reviewer. " \
        "Analyze the given content for clarity," \
        " grammar, structure, and usefulness." \
        " Suggest improvements if needed." \
        "Also rate the content out of 10.",
        model_client_stream=True,
    )

    topic = input("Enter topic: ").strip()
    if not topic or topic.isdigit():
        print("Invalid topic")
    else:
        gen_response = await generator_agent.run(task=f"Write a short article or summary on: {topic}")
        content = gen_response.messages[-1].content
        print("\nGenerated Content\n")
        print(content)

        review_response = await reviewer_agent.run(task=f"Review the following content and suggest improvements:\n\n{content}")
        print("\nReviewer Feedback\n")
        print(review_response.messages[-1].content)

    await model_client.close()

asyncio.run(main())
