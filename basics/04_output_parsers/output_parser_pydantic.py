from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import List
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    max_tokens=600
)


class MovieRecommendation(BaseModel):
    movie_name: str = Field(description="Name of the movie")
    year: int = Field(description="Release year")
    genre: List[str] = Field(description="List of genres")
    rating: float = Field(description="IMDb rating out of 10", ge=0, le=10)
    short_reason: str = Field(description="Short reason for recommendation")


def main():
    print("=== 04 - Pydantic Output Parser ===\n")

    parser = PydanticOutputParser(pydantic_object=MovieRecommendation)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a movie recommendation expert.\n{format_instructions}"),
        ("human", "{question}")
    ])

    chain = prompt | model | parser

    question = "Recommend one best sci-fi movie from the last 10 years."

    print(f"Question: {question}\n")

    response: MovieRecommendation = chain.invoke({
        "question": question,
        "format_instructions": parser.get_format_instructions()
    })

    print("✅ Structured Pydantic Output:")
    print(f"Movie Name     : {response.movie_name}")
    print(f"Year           : {response.year}")
    print(f"Genres         : {', '.join(response.genre)}")
    print(f"IMDb Rating    : {response.rating}/10")
    print(f"Reason         : {response.short_reason}")


if __name__ == "__main__":
    main()