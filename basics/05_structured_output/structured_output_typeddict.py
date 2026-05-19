# structured_output_typeddict.py
from langchain_openai import ChatOpenAI
from typing import TypedDict, List
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model="gpt-4o-mini")


# Define structure using TypedDict
class Recipe(TypedDict):
    recipe_name: str
    ingredients: List[str]
    prep_time_minutes: int
    calories: int
    is_vegetarian: bool
    short_description: str


def main():
    print("=== Structured Output using TypedDict ===\n")
    
    query = "Give me a healthy breakfast recipe for weight loss."

    print(f"Query: {query}\n")
    print("Waiting for structured response...\n")

    # This is the modern and easiest way
    structured_model = model.with_structured_output(Recipe)

    response = structured_model.invoke(query)

    # response is now a dictionary matching our TypedDict
    print("✅ Structured Response:")
    print(f"Recipe Name       : {response['recipe_name']}")
    print(f"Ingredients       : {', '.join(response['ingredients'])}")
    print(f"Prep Time         : {response['prep_time_minutes']} minutes")
    print(f"Calories          : {response['calories']} kcal")
    print(f"Vegetarian        : {response['is_vegetarian']}")
    print(f"Description       : {response['short_description']}")


if __name__ == "__main__":
    main()