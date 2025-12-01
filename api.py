from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from chatbot import ChatBotRAG
from fastapi.middleware.cors import CORSMiddleware

class PromptInput(BaseModel):
    prompt: str


model = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key="AIzaSyAkjWUe9SDS13LkaVAwBckTEXQbGyU-v4A",
)

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/text-embedding-004",
    google_api_key="AIzaSyAkjWUe9SDS13LkaVAwBckTEXQbGyU-v4A"
)

bot = ChatBotRAG(model=model, embeddings=embeddings)
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/chat")
def chat(input: PromptInput):
    response = bot.predict(input.prompt)
    return {"answer": response}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
