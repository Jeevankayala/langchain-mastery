from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing import TypedDict, List
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    max_tokens=600
)


# ====================== TypedDict Schema ======================
class RecipeTypedDict(TypedDict):
    """Using TypedDict - Simple & Lightweight"""
    recipe_name: str
    ingredients: List[str]
    prep_time_minutes: int
    calories: int
    is_vegetarian: bool
    short_description: str


# ====================== Pydantic Schema ======================
class RecipePydantic(BaseModel):
    """Using Pydantic - Most Powerful & Recommended"""
    recipe_name: str = Field(description="Name of the recipe")
    ingredients: List[str] = Field(description="List of ingredients")
    prep_time_minutes: int = Field(description="Preparation time in minutes")
    calories: int = Field(description="Estimated calories per serving")
    is_vegetarian: bool = Field(description="Whether the recipe is vegetarian")
    short_description: str = Field(description="Short attractive description")


def main():
    print("=== 05 - Structured Output Comparison ===\n")
    print("TypedDict vs Pydantic (with_structured_output)\n")
    
    query = "Suggest a healthy high-protein breakfast recipe under 400 calories."

    print(f"Query: {query}\n")
    print("=" * 60)

    # 1. TypedDict Approach
    print("\n1️⃣ Using TypedDict (Simpler):")
    structured_td = model.with_structured_output(RecipeTypedDict)
    response_td = structured_td.invoke(query)

    print(f"Recipe Name : {response_td['recipe_name']}")
    print(f"Calories    : {response_td['calories']}")
    print(f"Vegetarian  : {response_td['is_vegetarian']}")
    print(f"Type        : {type(response_td)} (Dictionary)")

    print("-" * 60)

    # 2. Pydantic Approach
    print("\n2️⃣ Using Pydantic (Recommended):")
    structured_pd = model.with_structured_output(RecipePydantic)
    response_pd: RecipePydantic = structured_pd.invoke(query)

    print(f"Recipe Name : {response_pd.recipe_name}")
    print(f"Calories    : {response_pd.calories}")
    print(f"Vegetarian  : {response_pd.is_vegetarian}")
    print(f"Type        : {type(response_pd)} (Pydantic Object)")

    print("\n" + "=" * 60)
    print("✅ Key Takeaways:")
    print("• TypedDict  → Simpler, lighter, no validation")
    print("• Pydantic   → Better validation, IDE support, methods, error handling")
    print("• Recommendation: Use **Pydantic** for most production use cases")


if __name__ == "__main__":
    main()