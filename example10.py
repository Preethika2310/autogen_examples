#streaming example
#token by token it will enable content
#shows token usage
 #using gemini models
import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.ui import Console
from autogen_core.models import ModelInfo
import os
from dotenv import load_dotenv

load_dotenv()

async def main():
    model_client = OpenAIChatCompletionClient(
        #gemini didnt give thw token count , gpt-4,4o too
        model="gemini-2.5-flash",  # or gemini-2.5 pro
        model_info=ModelInfo(
            vision=True,function_calling=True,json_output=True,family="unknown",
            structured_output=True
        ),
        api_key=os.getenv("GEMINI_API_KEY")
    )

    #creative writing agent with streaming
    writer_agent = AssistantAgent(
        name="creative_writer",
        model_client=model_client,
        system_message="You are a creative writer " \
        "specialising in science fiction. Write engaging stories with vivid " \
        "descriptions and compelling characters",
        model_client_stream=True,   #enable token streaming
    )
    
    print("Strating creative writing session...\n")

    #use console to display streaming output
    await Console(
        writer_agent.run_stream(task="""Write a short science fiction story about 
        a time traveller who discovers something unexpected about their past.
        Make it engaging and include dialogue"""),
        output_stats=True,  #Show token usage stats
    )

    await model_client.close()

asyncio.run(main())




