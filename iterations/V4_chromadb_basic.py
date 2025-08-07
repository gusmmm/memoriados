from google import genai
from google.genai import types
import os
from dotenv import load_dotenv

import textwrap
import chromadb
import numpy as np
import pandas as pd
from chromadb import Documents, EmbeddingFunction, Embeddings

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

client = genai.Client()

# list embedding models
print("Available embedding models:")
for model in client.models.list():
    if 'embedContent' in model.supported_actions:
        print(model.name) 

# documents to embed
DOCUMENT1 = """
  Operating the Climate Control System  Your Googlecar has a climate control
  system that allows you to adjust the temperature and airflow in the car.
  To operate the climate control system, use the buttons and knobs located on
  the center console.  Temperature: The temperature knob controls the
  temperature inside the car. Turn the knob clockwise to increase the
  temperature or counterclockwise to decrease the temperature.
  Airflow: The airflow knob controls the amount of airflow inside the car.
  Turn the knob clockwise to increase the airflow or counterclockwise to
  decrease the airflow. Fan speed: The fan speed knob controls the speed
  of the fan. Turn the knob clockwise to increase the fan speed or
  counterclockwise to decrease the fan speed.
  Mode: The mode button allows you to select the desired mode. The available
  modes are: Auto: The car will automatically adjust the temperature and
  airflow to maintain a comfortable level.
  Cool: The car will blow cool air into the car.
  Heat: The car will blow warm air into the car.
  Defrost: The car will blow warm air onto the windshield to defrost it.
"""
DOCUMENT2 = """
  Your Googlecar has a large touchscreen display that provides access to a
  variety of features, including navigation, entertainment, and climate
  control. To use the touchscreen display, simply touch the desired icon.
  For example, you can touch the \"Navigation\" icon to get directions to
  your destination or touch the \"Music\" icon to play your favorite songs.
"""
DOCUMENT3 = """
  Shifting Gears Your Googlecar has an automatic transmission. To
  shift gears, simply move the shift lever to the desired position.
  Park: This position is used when you are parked. The wheels are locked
  and the car cannot move.
  Reverse: This position is used to back up.
  Neutral: This position is used when you are stopped at a light or in traffic.
  The car is not in gear and will not move unless you press the gas pedal.
  Drive: This position is used to drive forward.
  Low: This position is used for driving in snow or other slippery conditions.
"""

documents = [DOCUMENT1, DOCUMENT2, DOCUMENT3]

# create embedding function
class GeminiEmbeddingFunction(EmbeddingFunction):
  def __init__(self):
        # Fix the deprecation warning by adding __init__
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
                contents=[doc],  # Wrap single document in list
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT",  # Use uppercase constant
                    title="Document embedding"
                )
            )
            embeddings.append(response.embeddings[0].values)
        
        return embeddings


# create a chromaDB database
def create_chroma_db(documents, name):
  #chroma_client = chromadb.Client()
  chroma_client = chromadb.PersistentClient(path="./chroma_db")
  # Check if collection already exists, if so, delete it first
  try:
    chroma_client.delete_collection(name=name)
  except:
    pass  # Collection doesn't exist yet, which is fine
  
  db = chroma_client.create_collection(
      name=name,
      embedding_function=GeminiEmbeddingFunction()
  )

  for i, d in enumerate(documents):
        db.add(
            documents=[d],  # ChromaDB expects a list
            ids=[str(i)]    # IDs should also be a list
        )
        print(f"Added document {i}")
    
  return db

     

# Set up the DB
print("Creating ChromaDB...")
db = create_chroma_db(documents, "google-car-db")

# To query later in another script:
# chroma_client = chromadb.PersistentClient(path="./chroma_db")
# db = chroma_client.get_collection(
    # name="google-car-db",
    # embedding_function=GeminiEmbeddingFunction()
# )

# confirm the collection is created
print("Retrieving sample data...")
sample_data = db.get(include=['documents', 'embeddings'])

df = pd.DataFrame({
    "IDs": sample_data['ids'][:3],
    "Documents": [doc[:100] + "..." for doc in sample_data['documents'][:3]],  # Truncate documents
    "Embeddings": [str(emb)[:50] + "..." for emb in sample_data['embeddings'][:3]]  # Truncate embeddings
})

print(df)

