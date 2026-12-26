from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(repo_id = "google/gemma-3-27b-it",task = "text_generation")

model = ChatHuggingFace(llm = llm)

result = model.invoke("Who is the Governor of Kerala?")

print(result.content)