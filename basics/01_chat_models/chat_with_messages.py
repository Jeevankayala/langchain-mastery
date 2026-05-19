from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    max_tokens=600
)

def main():
    print("=== 02 - Chat with Messages (Conversation History) ===\n")
    print("Type 'exit', 'quit', or 'q' to stop.\n")

    # Start with system message
    messages = [
        SystemMessage(content="You are a helpful, friendly, and concise AI assistant.")
    ]

    while True:
        user_input = input("You: ").strip()
        
        if user_input.lower() in ['exit', 'quit', 'q']:
            print("Goodbye!")
            break
            
        if not user_input:
            continue

        # Add user message to history
        messages.append(HumanMessage(content=user_input))

        # Get response
        response = model.invoke(messages)
        
        # Add AI response to history for memory
        messages.append(AIMessage(content=response.content))

        print(f"Assistant: {response.content}\n")


if __name__ == "__main__":
    main()