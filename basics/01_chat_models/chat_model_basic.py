from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

# Consistent model configuration across the repo
model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0.7,
    max_tokens=500
)

def main():
    print("=== 01 - Basic Chat Model ===\n")
    print("Type 'exit', 'quit', or 'q' to stop.\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['exit', 'quit', 'q']:
                print("Goodbye!")
                break
                
            if not user_input:
                continue
                
            print("Assistant: ", end="", flush=True)
            
            response = model.invoke(user_input)
            
            print(response.content)
            print()  # empty line for readability

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")

if __name__ == "__main__":
    main()