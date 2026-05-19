from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    max_tokens=500
)

output_parser = StrOutputParser()

def main():
    print("=== 04 - String Output Parser ===\n")
    print("Demonstrating the difference between raw output vs parsed string output.\n")

    prompt = ChatPromptTemplate.from_template(
        "Explain the following concept in simple words suitable for a 12-year-old child:\n\n{topic}"
    )

    # Without Parser
    print("--- 1. Without Output Parser (returns AIMessage) ---")
    chain_raw = prompt | model
    response_raw = chain_raw.invoke({"topic": "Machine Learning"})
    print(response_raw.content[:300] + "..." if len(response_raw.content) > 300 else response_raw.content)
    print(f"Type: {type(response_raw)}")
    print("-" * 70)

    # With StrOutputParser (Recommended for simple text)
    print("\n--- 2. With StrOutputParser (clean string) ---")
    chain = prompt | model | output_parser
    response = chain.invoke({"topic": "Machine Learning"})
    print(response)
    print(f"Type: {type(response)}")
    print("-" * 70)


if __name__ == "__main__":
    main()