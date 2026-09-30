from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-base-en-v1.5"

model = SentenceTransformer(MODEL_NAME)

text = "What is the punishment for a criminal offence?"

embedding = model.encode(text)

print("Embedding dimension:", len(embedding))