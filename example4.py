#multimodal-letting llms to handle other than text
#models capability verify - models.dev

import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import MultiModalMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core import Image
import PIL
import requests
from io import BytesIO
import os
from dotenv import load_dotenv
load_dotenv()

async def main() -> None:
    #model_client=restapi client to connect with llm
    model_client=OpenAIChatCompletionClient(  
        model="gpt-4o",  #make sure to use a vision-capable model
        api_key=os.getenv("OPENAI_API_KEY")
    )

    #create an agent that handles image
    vision_agent=AssistantAgent(
        name="vision_assistant",
        model_client=model_client,
        system_message="""You are an expert at describing and 
        analysing images in detail.""", 
    )

    #load an image from the web
    image_response=requests.get("https://i.abcnewsfe.com/a/a63a564c-6577-4a93-89df-7af7dee5de60/dino-1-ht-er-240110_1704903903782_hpMain.jpeg") #response will incl sts
    #image_response.content contains the image bytes(raw image)
    #in the below line BytesIO is used to convert bytes data to a file like obj
    #that PIL can read
    pil_image=PIL.Image.open(BytesIO(image_response.content))
    #convert to autogen Image
    img=Image(pil_image)

    #create a multi-modal message
    multi_modal_message=MultiModalMessage(
        content=["Describe this image in detail and tell me what mood it conveys.",img],
        source="user"
    )

    #run the agent with the image
    result=await vision_agent.run(task=multi_modal_message)
    print("Vision Analysis:",result.messages[-1].content)

    await model_client.close()
    

asyncio.run(main())
    