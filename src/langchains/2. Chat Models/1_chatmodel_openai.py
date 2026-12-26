from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

llm = ChatOpenAI(model = "gpt-6-luna", reasoning_effort="none",max_tokens=200,temperature = 1.8)

result = llm.invoke("Write a 5 line poem about me")
print(result.content)