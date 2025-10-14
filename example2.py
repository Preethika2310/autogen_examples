#weather agent
import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.ui import Console
from autogen_ext.models.openai import OpenAIChatCompletionClient
import requests
import os
from dotenv import load_dotenv

load_dotenv()

# Weather tool function
async def get_weather(location: str) -> str:
    """Get the current weather at a location"""
    try:
        API_KEY = os.getenv("OPEN_WEATHER_API_KEY")
        url = f"https://api.openweathermap.org/data/2.5/weather?q={location}&appid={API_KEY}&units=metric"
        response = requests.get(url, timeout=10)
        item = response.json()

        if response.status_code != 200 or 'main' not in item or 'weather' not in item:
            return f"Error: {item.get('message', 'Unable to fetch weather data')}"
        temp = item['main']['temp']
        desc = item['weather'][0]['description']
        return f"Current weather in {location}: {temp}°C, {desc}"

    except Exception as e:
        return f"Error: {str(e)}"

async def main():
    model_client = OpenAIChatCompletionClient(
        model="gpt-4o",
        api_key=os.getenv("OPENAI_API_KEY")
    )

    agent = AssistantAgent(
        name="Pree",
        model_client=model_client,
        tools=[get_weather],
        system_message="You're a assistant. "
                       "If the user enters anything other than a city name respond "
                       "with 'Invalid city' and do not provide any additional information.",
        model_client_stream=True,
    )

    print("Type a city name to get weather info. Type 'exit' to quit.\n")

    while True:
        location = input("Enter city name: ").strip()
        if location.lower() == "exit":
            print("Exiting weather assistant. Goodbye!")
            break

        response = agent.run_stream(task=f"What is the weather in {location}?")
        await Console(response)

    await model_client.close()

asyncio.run(main())
