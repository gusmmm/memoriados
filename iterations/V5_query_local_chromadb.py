from google import genai
from google.genai import types
import os
from dotenv import load_dotenv
import chromadb
import pandas as pd
from chromadb import Documents, EmbeddingFunction, Embeddings

# Load environment variables
load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

# Initialize Gemini client
client = genai.Client()

# Recreate the same embedding function used in V4
class GeminiEmbeddingFunction(EmbeddingFunction):
    def __init__(self):
        #super().__init__()
        pass
        
    def __call__(self, input: Documents) -> Embeddings:
        EMBEDDING_MODEL_ID = "gemini-embedding-001"
        
        # Handle both single documents and lists of documents
        if isinstance(input, str):
            input = [input]
            
        embeddings = []
        for doc in input:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL_ID,
                contents=[doc],
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",  # Same as V4 - NOT RETRIEVAL_QUERY
                    title="Document embedding" 
                )
            )
            embeddings.append(response.embeddings[0].values)
        
        return embeddings

chroma_client = chromadb.PersistentClient(path="./chroma_db")
db = chroma_client.get_collection(
    name="google-car-db",
    embedding_function=GeminiEmbeddingFunction()
)
# check the collection exists
if not db:
    raise ValueError("Collection 'google-car-db' does not exist.")
else:
    print("Collection 'google-car-db' exists.")

# Define a function to get the most relevant passage for a query
def get_relevant_passage(query, db):
  passage = db.query(query_texts=[query], n_results=1)['documents'][0][0]
  return passage

# Perform embedding search
passage = get_relevant_passage("touch screen features", db)

if passage:
    print("Found relevant passage:")
    print("=" * 50)
    print(passage)
else:
    print("No passage found or error occurred.")

# Test with multiple queries
test_queries = [
    "How to adjust temperature?",
    "touchscreen display",
    "shifting gears",
    "defrost windshield"
]

print("\n" + "=" * 50)
print("Testing multiple queries:")
for query in test_queries:
    print(f"\nQuery: {query}")
    result = get_relevant_passage(query, db)
    if result:
        print(f"Result: {result[:100]}...")
    else:
        print("No result found")

# make a prompt to pass into the Gemini API
def make_prompt(query, relevant_passage):
  escaped = relevant_passage.replace("'", "").replace('"', "").replace("\n", " ")
  prompt = ("""
    You are a helpful and informative bot that answers questions using text from the reference passage included below.
    Be sure to respond in a complete sentence, being comprehensive, including all relevant background information.
    However, you are talking to a non-technical audience, so be sure to break down complicated concepts and strike a friendly
    and converstional tone. If the passage is irrelevant to the answer, you may ignore it.
    QUESTION: '{query}'
    PASSAGE: '{relevant_passage}'

    ANSWER:
  """).format(query=query, relevant_passage=escaped)

  return prompt

# Create a prompt for the Gemini API
#query = "How do you use the touchscreen in the Google car?"
query = "how do I defrost the windshield in the Google car?"
passage = get_relevant_passage(f"{query}", db)
prompt = make_prompt(query, passage)
print("\n" + "=" * 50)
print(prompt)   

# Call the Gemini API
# print("\n" + "=" * 50)
# print("Calling the Gemini API...")
# MODEL_ID = "gemini-2.5-flash-lite" # @param ["gemini-2.5-flash-lite-preview-06-17", "gemini-2.5-flash", "gemini-2.5-pro"] {"allow-input":true, isTemplate: true}
# answer = client.models.generate_content(
#     model = MODEL_ID,
#     contents = prompt
# )
# print(answer.text)

# show the chromadb
def show_chromadb_contents(db, include_embeddings=False, max_content_length=200):
    """
    Display the contents of the ChromaDB collection
    
    Args:
        db: The ChromaDB collection object
        include_embeddings (bool): Whether to show embedding vectors (can be very long)
        max_content_length (int): Maximum length of document content to display
    
    Returns:
        pandas.DataFrame: A formatted view of the database contents
    """
    print(f"{'='*60}")
    print(f"CHROMADB COLLECTION CONTENTS")
    print(f"{'='*60}")
    
    # Get basic collection info
    collection_count = db.count()
    print(f"Collection Name: {db.name}")
    print(f"Total Documents: {collection_count}")
    
    if collection_count == 0:
        print("No documents found in the collection.")
        return None
    
    # Get all data from the collection
    # Note: 'ids' are always included by default, don't add to include list
    include_fields = ['documents', 'metadatas']
    if include_embeddings:
        include_fields.append('embeddings')
    
    all_data = db.get(include=include_fields)
    
    # Create a formatted display
    display_data = {
        'ID': all_data['ids'],  # IDs are always available
        'Document_Preview': [
            doc[:max_content_length] + "..." if len(doc) > max_content_length else doc 
            for doc in all_data['documents']
        ],
        'Document_Length': [len(doc) for doc in all_data['documents']],
        'Metadata': all_data.get('metadatas', ['N/A'] * len(all_data['ids']))
    }
    
    if include_embeddings:
        display_data['Embedding_Dimensions'] = [
            len(emb) if emb is not None else 0 for emb in all_data.get('embeddings', [])
        ]
        display_data['Embedding_Preview'] = [
            str(emb[:5]) + "..." if emb is not None and len(emb) > 5 else str(emb) 
            for emb in all_data.get('embeddings', [])
        ]
    
    # Create DataFrame for better formatting
    df = pd.DataFrame(display_data)
    
    print(f"\nCollection Contents:")
    print(df.to_string(index=False, max_colwidth=max_content_length))
    
    if include_embeddings:
        print(f"\nEmbedding Details:")
        for i, emb in enumerate(all_data.get('embeddings', [])):
            if emb is not None:
                print(f"Document {i}: {len(emb)} dimensions")
    
    print(f"\n{'='*60}")
    
    return df

def show_full_document(db, doc_id):
    """
    Display the full content of a specific document by ID
    
    Args:
        db: The ChromaDB collection object
        doc_id (str): The ID of the document to display
    """
    try:
        # IDs don't need to be in include list - they're always returned
        result = db.get(ids=[doc_id], include=['documents', 'metadatas'])
        
        if not result['documents']:
            print(f"No document found with ID: {doc_id}")
            return
        
        print(f"{'='*60}")
        print(f"FULL DOCUMENT CONTENT - ID: {doc_id}")
        print(f"{'='*60}")
        print(result['documents'][0])
        print(f"{'='*60}")
        
        if result['metadatas'] and result['metadatas'][0]:
            print(f"Metadata: {result['metadatas'][0]}")
            
    except Exception as e:
        print(f"Error retrieving document {doc_id}: {e}")

def search_and_display_results(db, query, n_results=3):
    """
    Search the database and display formatted results
    
    Args:
        db: The ChromaDB collection object
        query (str): The search query
        n_results (int): Number of results to return
    """
    print(f"{'='*60}")
    print(f"SEARCH RESULTS FOR: '{query}'")
    print(f"{'='*60}")
    
    try:
        results = db.query(
            query_texts=[query],
            n_results=n_results,
            include=['documents', 'distances', 'metadatas']  # 'ids' removed from here too
        )
        
        if not results['documents'][0]:
            print("No results found.")
            return
        
        for i, (doc_id, doc, distance, metadata) in enumerate(zip(
            results['ids'][0],  # IDs are always available
            results['documents'][0], 
            results['distances'][0],
            results['metadatas'][0]
        )):
            similarity_score = 1 - distance  # Convert distance to similarity
            print(f"\nResult #{i+1}")
            print(f"Document ID: {doc_id}")
            print(f"Similarity Score: {similarity_score:.4f}")
            print(f"Distance: {distance:.4f}")
            if metadata:
                print(f"Metadata: {metadata}")
            print(f"Content Preview: {doc[:300]}...")
            print("-" * 40)
            
    except Exception as e:
        print(f"Error searching database: {e}")

# Add this after your existing code to demonstrate the functions
if __name__ == "__main__":
    # Show database contents
    print("\n" + "="*60)
    print("DISPLAYING DATABASE CONTENTS")
    show_chromadb_contents(db, include_embeddings=True, max_content_length=150)
    
    # Show a specific document in full
    print("\n" + "="*60)
    print("SHOWING FULL DOCUMENT")
    show_full_document(db, "0")  # Show first document
    
    # Enhanced search display
    print("\n" + "="*60)
    print("ENHANCED SEARCH RESULTS")
    search_and_display_results(db, "touchscreen features", n_results=2)