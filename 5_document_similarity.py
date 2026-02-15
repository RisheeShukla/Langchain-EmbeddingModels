from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
embedding=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
documents=[
    "Delhi is the capital of India which is beautiful",
    "Kolkata is the capital of West Bengal",
    "Paris is the capital of France"
]
query="Tell me about Delhi"
doc_embedding=embedding.embed_documents(documents)
query_embedding=embedding.embed_query(query)
print(cosine_similarity([query_embedding],doc_embedding))
score=cosine_similarity([query_embedding],doc_embedding)[0]
index,score=sorted(list(enumerate(score)),key=lambda x:x[1])[-1]
print(documents[index])
print("similarity score is",score)


















