import asyncio
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import StructuredMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core.models import ModelInfo
from pydantic import BaseModel
from typing import List, Literal
import os
from dotenv import load_dotenv

load_dotenv()

class BookReview(BaseModel):
    title: str
    author: str
    genre: List[str]
    rating: int  
    sentiment: Literal["positive", "negative", "mixed"]
    summary: str
    themes: List[str]
    pros: List[str]
    cons: List[str]
    recommendation: str

async def main() -> None:
    book_name = input("Enter the book name: ")
    model_client = OpenAIChatCompletionClient(
        model="gemini-2.5-flash",  # or gemini-2.5-flash
        model_info=ModelInfo(
            vision=True,function_calling=True,json_output=True,family="unknown",
            structured_output=True
        ),
        api_key=os.getenv("GEMINI_API_KEY")
    )

    book_critic_agent = AssistantAgent(
        name="book_critic",
        model_client=model_client,
        system_message="""You are a professional book critic. \
        Analyze books thoroughly and provide structured reviews.""",
        output_content_type=BookReview,
    )

    print("=== BOOK REVIEW ===")
    book_result = await book_critic_agent.run(task=f"Review the book '{book_name}'")

    if isinstance(book_result.messages[-1], StructuredMessage):
        review = book_result.messages[-1].content
        print(f"====Title====: {review.title}")
        print(f"====Author====: {review.author}")
        print(f"====Genre====: {', '.join(review.genre)}")
        print(f"====Rating====: {review.rating}/10")
        print(f"====Sentiment====: {review.sentiment}")
        print(f"====Summary====: {review.summary}")
        print(f"====Themes====: {', '.join(review.themes)}")
        print(f"====Pros====: {', '.join(review.pros)}")
        print(f"====Cons====: {', '.join(review.cons)}")
        print(f"====Recommendation====: {review.recommendation}")

    await model_client.close()

asyncio.run(main())
