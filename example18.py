#hierarchial workflow example
import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.teams import SelectorGroupChat
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient
import os
from dotenv import load_dotenv
 
load_dotenv()
 

async def main() -> None:
    model_client = OpenAIChatCompletionClient(
        model="gpt-4o",
        api_key=os.getenv("OPENAI_API_KEY")
    )

    #support_triage: Triage/Dispatcher(Entry point)
    support_triage=AssistantAgent(
        name="support_triage",
        model_client=model_client,
        system_message="""You are level 1 support triage.
           Classify incoming support tickets:
           - simple/FAQ -> level1_support
           - technical issues -> level2_support
           - complex/engineering-> level3_support
           - account/billing -> billing_specialist
           Always route to the appropriate level and provide ticket summary.""",
           description="Support Triage-routes ticketss to appropriate level"
    )

    #level1:Basic support
    level1_support=AssistantAgent(
        name="level1_support",
        model_client=model_client,
        system_message="""You are a level 1 support. handle basic questions and 
        common issues. If the issues is beyond your scope escalate to level2 with 'ESCALATE_L2'
        and full context. Try to resolve simple password resets, account
        questions, and basic troubleshooting first.""",
        description="Level 1 Support - handles basic user questions"
    )

    #level2:technical support
    level2_support=AssistantAgent(
        name="level2_support",
        model_client=model_client,
        system_message="""You are a level 2 technical support. handle complex technical
        issues.You have access to advanced diagnostic tools and can perform
         systen checks. If the issues is beyond your scope escalate to level 3
         with 'ESCALATE_L3'""",
        description="Level 2 Support - handles technical troubleshooting"
    )

    #level3:engineering support
    level3_support=AssistantAgent(
        name="level3_support",
        model_client=model_client,
        system_message="""You are a level 3 engineering support. handle the most 
        complex technical issues.You can system logs, modify 
        configurations, coordinate with development teams.
        Provide detailed technical analysis and permanent solutions.""",
        description="Level 3 Support - handles engineering level issues"
    )

    #specialised: Billing support
    billing_specialist=AssistantAgent(
        name="billing_specialist",
        model_client=model_client,
        system_message="""You are a billing specialist.Handle all account,
        payment and subscription issues.
        You have access to billing systems and can process refunds,
        upgrades, and account changes.
        Escalate only if legal or executiveapproval is needed.""",
        description="Billing specialist-handles account and payment issues"
    )

    #supervisory:Support manager
    support_manager=AssistantAgent(
        name="support_manager",
        model_client=model_client,
        system_message="""You are the support Manager. You oversee all support
        operations. You handle escalations from all levels, make policy decisions
        and coordinate with other departments.
        You also handle VIPcustomers and complex multi-department issues.""",
        description="Support Manager -  supervises all support operations"
    )

    #create selector model
    selector_model=OpenAIChatCompletionClient(
        model="gpt-4o",
        api_key=os.getenv("OPENAI_API_KEY")
    )


    #create support hierarchy
    #selectorGroupChat is an agent team that uses a generative model 
    #to dynamically select the next speaker in a multi-agent conversation
    support_team=SelectorGroupChat(
        participants=[
            support_triage,level1_support,level2_support,
            level3_support,billing_specialist,support_manager
        ],
        model_client=selector_model,
        termination_condition=MaxMessageTermination(12),
        allow_repeated_speaker=True
    )

    print("=== MULTI_LEVEL SUPPORT HIERARCHY ===")

    #test different support scenarios
    support_tickets=[
        "I forgot my password and cant log into my account. can you help me reset it?"
        #"""My api calls are returning 500 errors intermittently.
        # This started happening after yesterdays deployment.""",
        #"""Our entire production system is down.Database connections are failing
        #and we're losing revenue every minute."""
    ]

    for i,ticket in enumerate(support_tickets,1):
        print(f"\n--- SUPPORT TICKET #{i} ---")
        print(f"Customer Issue: {ticket}")
        print("-"*60)

        await Console(support_team.run_stream(
            task=f"New support ticket:{ticket}"
        ))

        #reset for next ticket
        if i < len(support_tickets):
            await support_team.reset()
            print("\n"+"="*80)

    await model_client.close()
    await selector_model.close()

asyncio.run(main())

    
