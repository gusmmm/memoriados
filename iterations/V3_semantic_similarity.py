from google import genai
from google.genai import types
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), '..', '.env'))

client = genai.Client()

texts = [
    "What is the meaning of life?",
    "What is the purpose of existence?",
    "How do I bake a cake?"
]

result = [
    np.array(e.values) for e in client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts,
        config=types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY", output_dimensionality=768)).embeddings
]

# Calculate cosine similarity. Higher scores = greater semantic similarity.

embeddings_matrix = np.array(result)
similarity_matrix = cosine_similarity(embeddings_matrix)

# Display the embeddings matrix
print("EMBEDDINGS MATRIX:")
print("Shape:", embeddings_matrix.shape)
print(embeddings_matrix)
print("\n" + "="*50 + "\n")

# Display the similarity matrix
print("SIMILARITY MATRIX:")
print("Shape:", similarity_matrix.shape)
print(similarity_matrix)
print("\n" + "="*50 + "\n")

# Display similarity matrix with text labels for better readability
print("SIMILARITY MATRIX WITH LABELS:")
print(f"{'':30}", end="")
for j, text in enumerate(texts):
    print(f"{j:>8}", end="")
print()

for i, text1 in enumerate(texts):
    print(f"{i} - {text1[:25]:25}", end="")
    for j in range(len(texts)):
        print(f"{similarity_matrix[i, j]:8.4f}", end="")
    print()

print("\n" + "="*50 + "\n")

for i, text1 in enumerate(texts):
    for j in range(i + 1, len(texts)):
        text2 = texts[j]
        similarity = similarity_matrix[i, j]
        print(f"Similarity between '{text1}' and '{text2}': {similarity:.4f}")