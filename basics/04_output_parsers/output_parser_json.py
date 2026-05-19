from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv
import json

load_dotenv()

model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    max_tokens=800
)

json_parser = JsonOutputParser()

def main():
    print("=== 04 - JSON Output Parser ===\n")

    prompt = ChatPromptTemplate.from_template(
        """Answer the question and return the response in valid JSON format only.
        No explanations or extra text.

        Question: {question}
        """
    )

    chain = prompt | model | json_parser

    questions = [
        "Give me details of 3 popular programming languages",
        "Suggest 2 healthy Indian breakfast recipes with ingredients",
        "What are the top 3 benefits of daily meditation?"
    ]

    for i, question in enumerate(questions, 1):
        print(f"Question {i}: {question}")
        print("Waiting for JSON response...\n")
        
        response = chain.invoke({"question": question})
        
        print("Response Type:", type(response))
        print("Parsed JSON:")
        print(json.dumps(response, indent=2))
        print("-" * 80, "\n")


if __name__ == "__main__":
    main()