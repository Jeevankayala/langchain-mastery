from langchain_openai import OpenAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
from constants import DOCUMENTS
from dotenv import load_dotenv

load_dotenv()

# Initialize embeddings model
embeddings = OpenAIEmbeddings(
    model="text-embedding-3-large",
    dimensions=384,           # Smaller dimension = faster & cheaper
)

def main():
    print("=== 03 - Embeddings & Semantic Search ===\n")
    print("Type 'exit', 'quit', or 'q' to stop.\n")
    
    print("Computing document embeddings (this happens only once)...")
    doc_embeddings = embeddings.embed_documents(DOCUMENTS)
    print(f"✅ Successfully embedded {len(DOCUMENTS)} documents.\n")
    
    print("You can now ask questions. The system will find the most relevant documents.\n")

    while True:
        try:
            query = input("Query: ").strip()
            
            if query.lower() in ['exit', 'quit', 'q']:
                print("Goodbye!")
                break
                
            if not query:
                continue

            # Embed the query
            query_embedding = embeddings.embed_query(query)
            
            # Calculate similarity scores
            similarities = cosine_similarity([query_embedding], doc_embeddings)[0]
            
            # Show results
            print(f"\n🔍 Top matches for: '{query}'\n")
            
            # Sort by similarity score (best to worst)
            sorted_indices = similarities.argsort()[::-1]
            
            for rank, idx in enumerate(sorted_indices[:]):   # Show all docs but in sorted order
                score = similarities[idx]
                doc_preview = DOCUMENTS[idx][:150] + "..." if len(DOCUMENTS[idx]) > 150 else DOCUMENTS[idx]
                print(f"{rank+1}. Score: {score:.4f} | {doc_preview}")
                print()
                
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}")

if __name__ == "__main__":
    main()