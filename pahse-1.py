import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from pinecone import Pinecone
from langchain_pinecone import PineconeVectorStore
import google.generativeai as genai

# Load environment variables
load_dotenv()

# Configure genai with the API key
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# Initialize Gemini model with system instruction
system_instruction = """
You have to behave like an Artificial Intelligence and Machine Learning Teacher.  
You will be given a context of relevant information and a user question.  
Your task is to answer the user's question based ONLY on the provided context.  
If the answer is not in the context, you must say "I could not find the answer in the provided document."  
Keep your answers clear, concise, and educational, explaining concepts step by step as a good teacher would.
"""
model = genai.GenerativeModel(
    "gemini-2.0-flash",  # Kept as-is; valid model as of August 2025
    system_instruction=system_instruction
)

# Get the folder where the script is located
base_dir = os.path.dirname(os.path.abspath(__file__))

# Build the full path to the PDF inside "data"
pdf_path = os.path.join(base_dir, "data", "mimoDLW23.pdf")

# Phase 1: Storing vectors into Pinecone vector DB
def load_pdf():
    """Load and parse the PDF file."""
    pdf_loader = PyPDFLoader(pdf_path)
    raw_docs = pdf_loader.load()
    print(f"Loaded {len(raw_docs)} pages from PDF")
    return raw_docs

def chunk_documents(raw_docs):
    """Split documents into chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunked_docs = text_splitter.split_documents(raw_docs)
    print(f"Created {len(chunked_docs)} chunks")
    print("Sample chunks:", chunked_docs[:2])
    return chunked_docs

# Initializing the Embedding model
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",  # Equivalent of text-embedding-004
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# Example: Embed a query (for testing)

vector = embeddings.embed_query("Hello Gemini!")

# print("Vector length:", len(vector))

# Initialize Pinecone client
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))

# Connect to an existing index

index_name = os.getenv("PINECONE_INDEX_NAME")
pinecone_index = pc.Index(index_name)

# print("Connected to Pinecone index:", index_name)

# Run pipeline to load and upload documents (comment out after first run if not needed)
# docs = load_pdf()
# chunks = chunk_documents(docs)
# vectorstore = PineconeVectorStore.from_documents(
#     documents=chunks,
#     embedding=embeddings,
#     index_name=index_name,  # string name of Pinecone index
#     namespace="abhidb"      # optional
# )
# print("✅ Documents uploaded into Pinecone successfully!")

# History (conversation turns)
history = []

def chatting(user_problem):
    try:
        # Embed the user query
        query_vector = embeddings.embed_query(user_problem)
        # print("Vector length:", len(query_vector))
        # print("Sample vector:", query_vector[:5])  # show first 5 numbers

        # Run query against Pinecone
        search_results = pinecone_index.query(
            vector=query_vector,
            top_k=10,
            include_metadata=True,
            namespace="abhidb"  # Match the namespace used during upload
        )

        # Build context from results
        context = "\n\n---\n\n".join(
            match["metadata"].get("text", "") for match in search_results["matches"]
        )
        # print("Retrieved context:\n", context)

        # Format the prompt with context and question
        prompt = f"Context: {context}\n\nQuestion: {user_problem}"

        # Add user message to history
        history.append({
            "role": "user",
            "parts": [{"text": prompt}]
        })

        # Generate response
        response = model.generate_content(
            contents=history
        )

        # Append model reply to history
        history.append({
            "role": "model",
            "parts": [{"text": response.text}]
        })

        # Print model reply
        print("\nAI Response:")
        print(response.text)
    except Exception as e:
        print(f"Error during chatting: {str(e)}")

def main():
    # Optional: Test standalone generation
    # response = model.generate_content("Explain AI vs ML in simple terms.")
    # print(response.text)

    while True:  # Infinite loop for chatting
        user_problem = input("Ask me anything--> ")
        if user_problem.lower() in ["exit", "quit"]:  # Add exit condition
            break
        chatting(user_problem)

if __name__ == "__main__":
    main()