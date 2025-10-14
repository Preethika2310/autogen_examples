#conversation agent 
import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient
import os
from dotenv import load_dotenv
load_dotenv()

async def main() -> None:
    model_client=OpenAIChatCompletionClient( #restapi client to connect openai model
        model="gpt-4o",
        api_key=os.getenv("OPENAI_API_KEY")
    )

    #create two agents with different roles
    teacher=AssistantAgent(
        name="teacher",
        model_client=model_client, #brain
        system_message="""You are a math teacher.Explain concepts clearly and ask
        follow-up questions.""",  #roles and goals
        model_client_stream=True,  #optional
    )

    #for student
    student=AssistantAgent(
        name="student",
        model_client=model_client,
        system_message="""you are an eager student learning math.
        Ask questions when confused.""",
        model_client_stream=True,
    )
    #you are an eager student learning math.Ask questions when confused

    #start conversation from teachers perspective
    teacher_result= await teacher.run(task="Explain what a probability is to a beginner")
    print("=========Teacher========:",teacher_result.messages[-1].content)

    student_result=await student.run(task=f"The teacher said:{teacher_result.messages[-1].content}.Please ask a clarifying question about probablities")
    print("========Student========:",student_result.messages[-1].content)


    #teacher answers 
    teacher_result=await teacher.run(task=f"The student asked:{student_result.messages[-1].content}. Please provide a detailed answer.")
    print("======Teacher:======",teacher_result.messages[-1].content)
    
    await model_client.close()

asyncio.run(main())

