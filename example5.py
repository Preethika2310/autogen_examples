#custom tools example
#here one agent with three tools
#ai agents autonomy is tested
#autonomy-independent it works on its own terms (self run)
import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_ext.models.openai import OpenAIChatCompletionClient
import os
from dotenv import load_dotenv
import random 
import math

load_dotenv()

#define custom tools
#tool should have description , correct name , output of func
async def calculate_circle_area(radius:float) -> str:
    """Calculate the area of a circle given its radius.""" #tool description
    print(f"Calculating area for radius:{radius}")
    area=math.pi*radius**2
    return f"The area of a circle with radius {radius} is {area:2f} square units."

async def roll_dice(sides:int=6,count:int=1) -> str:
    """Roll dice and return the results."""
    if count<1 or count>10:
        return "Can only roll between 1 and 10 dice at a time."
    if sides < 2 or sides > 100:
        return "Dice must have between 2 and 100 sides."

    results=[random.randint(1,sides) for _ in range(count)]
    total=sum(results)

    return f"Rolled {count}d{sides}:{results}(Total:{total})"


async def get_random_fact() -> str:
    """Get a random interesting fact."""
    facts=[
        "The Sahara Desert can reach freezing temperatures at night."
        "Canada has more lakes than the rest of the world combined."
        "Honey never spoils. Archaeologists found pots of it in ancient Egyptian tombs—still edible!"
        "Bananas are berries, but strawberries aren’t."
        "The Eiffel Tower can grow over 6 inches taller in summer due to heat expansion.s"
        "The shortest war in history was between Britain and Zanzibar in 1896—it lasted 38 minutes."
    ]
    return random.choice(facts)

async def main() -> None:
    model_client=OpenAIChatCompletionClient(
        model="gpt-4",
        api_key=os.getenv("OPENAI_API_KEY")
    )
    
    #Create agent with multiple tools
    tool_agent=AssistantAgent(
        name="tool_master",
        model_client=model_client,
        #tool registry - we cannot call only we can add n no of tools
        #lets llms to discover tools
        tools=[calculate_circle_area,roll_dice,get_random_fact],
        system_message="""You are a helpful assistant with access to various tools.
        Use them to help users with calculations,games, and intersting facts.
        You must call max 2 tools per request.
        You dont have access to call more than 2 tools at a time""",
        max_tool_iterations=2, #allow multiple tool call
    )

    #FYI:max_tool_iterations is at most 3 iterations of tool calls before stopping the loop
    #The agent can be configured to execute multiple iterations until the model stops
    #generating tool calls or the maximum number of iterations is reached

    tasks=[
        "Calculate the area of circle with radius 5",
        "Roll the dice with random sides and number of your choice",
        "Tell me a random fact",
        "Roll 2 six-sided dice",
        """Calculate the area of circle with radius 7 and roll 4 ten-sided dice,and
        tell me a random fact"""
    ]
    for task in tasks:
        print(f"\nTask: {task} ")
        result=await tool_agent.run(task=task)
        print(f"Response:{result.messages[-1].content}")
    
    await model_client.close()

asyncio.run(main())



