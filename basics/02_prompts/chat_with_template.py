from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage
from dotenv import load_dotenv
from prompts import CHAT_PROMPT_TEMPLATE

load_dotenv()

model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    max_tokens=600
)

def main():
    print("=== 02 - Chat with Prompt Template + Memory ===\n")
    print("Type 'exit' or 'quit' to stop.")
    print("Type 'clear' to reset conversation history.\n")

    chat_history = []   # List of message objects

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ['exit', 'quit', 'q']:
            print("Goodbye!")
            break

        if user_input.lower() == 'clear':
            chat_history.clear()
            print("✅ Chat history cleared!\n")
            continue

        if not user_input:
            continue

        # Prepare input for template
        prompt_input = {
            "chat_history": chat_history,
            "input": user_input
        }

        # Apply prompt template
        prompt = CHAT_PROMPT_TEMPLATE.invoke(prompt_input)

        # Get response from model
        response = model.invoke(prompt)

        # Update history
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=response.content))

        print(f"Assistant: {response.content}\n")


if __name__ == "__main__":
    main()