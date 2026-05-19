# structured_output_pydantic.py
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing import List
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")


# Define structure using Pydantic
class Recipe(BaseModel):
    recipe_name: str = Field(description="Name of the recipe")
    ingredients: List[str] = Field(description="List of ingredients")
    prep_time_minutes: int = Field(description="Preparation time in minutes")
    calories: int = Field(description="Estimated calories per serving")
    is_vegetarian: bool = Field(description="Whether the recipe is vegetarian")
    short_description: str = Field(description="Short attractive description")


def main():
    print("=== Structured Output using Pydantic ===\n")
    
    query = "Suggest a high-protein dinner recipe for muscle gain."

    print(f"Query: {query}\n")
    print("Waiting for structured response...\n")

    structured_model = model.with_structured_output(Recipe)

    response: Recipe = structured_model.invoke(query)

    # response is now a Pydantic object
    print("✅ Structured Response:")
    print(f"Recipe Name       : {response.recipe_name}")
    print(f"Ingredients       : {', '.join(response.ingredients)}")
    print(f"Prep Time         : {response.prep_time_minutes} minutes")
    print(f"Calories          : {response.calories} kcal")
    print(f"Vegetarian        : {response.is_vegetarian}")
    print(f"Description       : {response.short_description}")


if __name__ == "__main__":
    main()