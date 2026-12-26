from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding_model = OpenAIEmbeddings(model = "text-embedding-3-small", dimensions = 64)

result = embedding_model.embed_query("I am from Kottayam,Kerala")
print(str(result))