#memory
#reflection pattern
import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.ui import Console
from autogen_core.model_context import BufferedChatCompletionContext
from autogen_core.models import ModelInfo
import os
from dotenv import load_dotenv

load_dotenv()

async def main() -> None:
    model_client=OpenAIChatCompletionClient(
        model="gemini-2.5-flash",   
        model_info=ModelInfo(vision=True,function_calling=True,json_output=True,
                             family="unknown",structured_output=True),
        api_key=os.getenv("GEMINI_API_KEY")
    )

    #create model contexts with diff buffer sixes for memory management
    strategist_context=BufferedChatCompletionContext(buffer_size=5)
    #keeps the last 5 messages (including system message)
    analyst_context=BufferedChatCompletionContext(buffer_size=8)
    #keeps the last 8 messages (including system message)

    #create agents with diff memory contexts
    strategist=AssistantAgent(
        name="strategist",
        model_client=model_client,
        model_context=strategist_context,  #keep only last 5 messages in context
        system_message="""You are a business strategist.
        Focus on high lecel strategy and planning.""",
        model_client_stream=True,
    )

    analyst=AssistantAgent(
        name="analyst",
        model_client=model_client,
        model_context=analyst_context,   #keep more context for detailed analysis
        system_message="""You are a financial analyst.
        Provide detailed financial analysis and projections.""",
        model_client_stream=True,
    )

    #create team
    team=RoundRobinGroupChat(
        [strategist,analyst],
        termination_condition=MaxMessageTermination(8)
    )

    print("===== CUSTOM CONTEXT MANAGEMENT =====")
    result= await Console(team.run_stream(task="""Analyse the business potential of entering the
    electric vehicle market in India.Consider both strategic and financial aspects."""))

    print(result)

    #inspect the conversation
    print(f"\n======Total Messages=======: {len(result.messages)}")
    print(f"======Stop reason=======: {result.stop_reason}")

    #reset and continue with new context
    #await team.reset()
    
    #print("\n===== NEW CONVERSATION AFTER RESET =====")
    #await Console(team.run_stream(task="Now analyse the renewable energy sector instead."))

    await model_client.close()

asyncio.run(main())
