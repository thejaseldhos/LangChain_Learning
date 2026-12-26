from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model = "gpt-6-luna")

result = llm.invoke("Who is the President of India?")
print(result.content)