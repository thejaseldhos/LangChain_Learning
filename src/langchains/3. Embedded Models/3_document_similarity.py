from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

load_dotenv()

embedding_model = OpenAIEmbeddings(model = "text-embedding-3-small", dimensions = 1200)

documents = ["Lionel Messi is an Argentine footballer widely regarded as one of the greatest players in history. His exceptional dribbling, passing, and goal-scoring abilities helped Argentina win the 2022 FIFA World Cup.",
"Cristiano Ronaldo is a Portuguese footballer known for his incredible athleticism, powerful shooting, and dedication. He has won numerous individual awards and achieved remarkable success across several European football clubs.",
"Neymar Jr. is a Brazilian footballer celebrated for his creativity, technical skills, and impressive dribbling. He has represented major football clubs, including Barcelona and Paris Saint-Germain, throughout his career.",
"Pelé was a legendary Brazilian footballer who won three FIFA World Cups. His extraordinary talent, goal-scoring ability, and contributions to football made him an internationally recognised sporting icon.",
"Diego Maradona was an Argentine football legend famous for his outstanding ball control, creativity, and leadership. He played a crucial role in helping Argentina win the 1986 FIFA World Cup."]

query = "What was the contribution of Ronaldo to Football?"

docs_results = embedding_model.embed_documents(documents)
query_result = embedding_model.embed_query(query)

scores = cosine_similarity([query_result],docs_results)[0]

index,score = sorted(list(enumerate(scores)),key = lambda x:x[1])[-1]

print(query)
print(documents[index])
print("Similarity score is : ",score)