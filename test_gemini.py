from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

print("Connecting to Gemini...", flush=True)

llm = ChatGoogleGenerativeAI(
    model="gemini-3.8-flash",
    temperature=0,
    timeout=30,
    max_retries=0
)

print("Sending request...", flush=True)

response = llm.invoke("Say hello in one sentence.")

print(response.text)