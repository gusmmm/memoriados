# general instructions for copilot
- always follow this instructions before thinking and writing code
- this repo is a Python project
- use .env file in the root of the project for environment variables
- use uv to manage packages and dependencies and run all code
- the project is about creating AI agents with session memory and long-term memory
- the agents are google genai agents. Use the latest version of google-genai. Use the internet for research and implementation details.
- we will use the gemini-2.5-flash-lite as the base model for our agents.
- we will use the gemini-embedding-001 model as the embedding model for our agents.

# references
- for help on how to use the latest version of google-genai go to the internet at https://pypi.org/project/google-genai/
- for help on how to use the embedding model go to the internet at https://ai.google.dev/gemini-api/docs/embeddings and https://github.com/google-gemini/cookbook/blob/main/quickstarts/Embeddings.ipynb
    - we will use semantic search to find relevant information for our agents. Use a task_type of RETRIEVAL_QUERY and RETRIEVAL_DOCUMENT: These are essential for information retrieval tasks. Use RETRIEVAL_QUERY for the user's search query and RETRIEVAL_DOCUMENT for the texts in the database that you want to search through. This is the foundation for building effective semantic search and RAG systems.
- For the new embeddings model, embedding-001, there is a new task type parameter and the optional title (only valid with task_type=RETRIEVAL_DOCUMENT).
- These new parameters apply only to the newest embeddings models.The task types are in this table:
Task Type 	Description
RETRIEVAL_QUERY 	Specifies the given text is a query in a search/retrieval setting.
RETRIEVAL_DOCUMENT 	Specifies the given text is a document in a search/retrieval setting.
SEMANTIC_SIMILARITY 	Specifies the given text will be used for Semantic Textual Similarity (STS).
CLASSIFICATION 	Specifies that the embeddings will be used for classification.
CLUSTERING 	Specifies that the embeddings will be used for clustering.

# database
- we will use a local chromaDB database to store the session memory and long-term memory of the agents.
- the reference for the chromaDB database is at https://github.com/google-gemini/cookbook/blob/main/examples/chromadb/Vectordb_with_chroma.ipynb
