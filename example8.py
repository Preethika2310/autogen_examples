#structured output example - book review
#this version uses google gemini 2.5 pro model as openai api key validity over
import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import StructuredMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.models import ModelInfo
from pydantic import BaseModel
from typing import List,Literal
import os
from dotenv import load_dotenv

load_dotenv()

#Define structured output models
class MovieReview(BaseModel):
    title: str
    genre: List[str]
    rating:int #1-10 scale
    sentiment:Literal["positive","negative","mixed"]
    summary:str
    pros:List[str]
    cons:List[str]
    recommendation:str

async def main() -> None:
    movie_name=input("Enter the movie name:")
    #for gemini too we r using openaicompl because they set stds that is to be followed
    model_client=OpenAIChatCompletionClient(
        model="gemini-2.5-flash",   #also use pro instead of flash it works 
        model_info=ModelInfo(vision=True,function_calling=True,json_output=True,
                             family="unknown",structured_output=True),
        api_key=os.getenv("GEMINI_API_KEY")
    )

    #movie review agent
    movie_critic_agent=AssistantAgent(
        name="movie_critic",
        model_client=model_client,
        system_message="""You are a professional movie critic.  \
        Analyse movie thoroughly and provide structured reviews.""",
        output_content_type=MovieReview,   #structured output
    )

    #test movie review
    print("=== MOVIE REVIEW ===")
    movie_result = await movie_critic_agent.run(task=f"Review the movie {movie_name}")
    #movie_result=await movie_critic_agent.run(task="Review the movie 'Inception' directed by Christopher Nolan")
    #this is hardcoded input 

    if isinstance(movie_result.messages[-1],StructuredMessage):
        review=movie_result.messages[-1].content
        print(f"====Title====: {review.title}")
        print(f"====Genre====: {', '.join(review.genre)}")
        print(f"====Rating====: {review.rating}/10")
        print(f"====Sentiment====: {review.sentiment}")
        print(f"====Summary====: {review.summary}")
        print(f"====Pros====: {', '.join(review.pros)}")
        print(f"====Cons====: {', '.join(review.cons)}")
        print(f"====Recommendation====: {review.recommendation}")

    await model_client.close()

asyncio.run(main())