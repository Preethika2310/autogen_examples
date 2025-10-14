import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
import os
from dotenv import load_dotenv 
load_dotenv()

openai_api_key=os.getenv("OPENAI_API_KEY")
print(openai_api_key)

async def main()-> None:
    model_client=OpenAIChatCompletionClient(
        model="gpt-4o",
        api_key=openai_api_key

    )
    #print(model_client)

    #create an assistant agent
    agent=AssistantAgent("assistant",model_client=model_client)

    #run a simple task
    print(await agent.run(task="Say Hello World!"))
    print("=========RESPONSE RECEIVED FROM MODEL=========") #THIS WILL PRINT AFTER MODEL

    #close the client connction
    await model_client.close()

asyncio.run(main())

