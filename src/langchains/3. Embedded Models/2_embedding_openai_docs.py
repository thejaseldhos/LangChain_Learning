from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding_model = OpenAIEmbeddings(model = "text-embedding-3-small", dimensions = 64)

documents = ["Kerala is a beautiful place",
             "Capital of Kerala is Trivandrum",
             "It borders with Tamil Nadu and Karnataka"]

doc_results = embedding_model.embed_documents(documents)
print(str(doc_results))