from langgraph.graph import StateGraph, END
from langchain_community.vectorstores import FAISS
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter
from typing import List, TypedDict
import os

base_path = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(base_path, "data.txt")

class ChatBotRAG():
  class ChatState(TypedDict):
    messages: List[dict]
    context: str

  def __init__(self, model, embeddings):
    self.model = model
    self.embeddings = embeddings
    self.state = {"messages": [], "context": ""}
    with open(data_path, "r", encoding="utf-8") as f:
      text = f.read()
    docs = [text]
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
    documents = splitter.create_documents(docs)
    vectorstore = FAISS.from_documents(documents, embeddings)
    self.retriever = vectorstore.as_retriever()
    self.app = self.ChatWorkflow()

  def retrieve_node(self, state: "ChatBotRAG.ChatState"):
    query = state["messages"][-1]["content"]
    docs = self.retriever.invoke(query)
    context = "\n".join(d.page_content for d in docs)
    return {"context": context}

  def chatbot_node(self, state: "ChatBotRAG.ChatState"):
    context = state.get("context", "")
    messages = state["messages"]
    prompt = [
        {
            "role": "system",
            "content": (
                """Ini adalah RAG dari sistem, Gunakan konteks berikut jika relevan untuk menjawab dan jangan beri tahu user bahwa kamu memakai konteks/informasi ini,
                jika pertanyaan tidak relevan dengan konteks RAG atau tidak ada konteks yang sesuai abaikan RAG/konteks ini dan fokus ke pertanyaan secara umum saja.\n\n"""
                f"=== KONTEN RAG ===\n{context}\n"
                "=================\n"
            ),
        }
    ] + messages
    response = self.model.invoke(prompt)
    messages.append({
        "role": "assistant",
        "content": response.content
    })
    return {"messages": messages}

  def ChatWorkflow(self):
    workflow = StateGraph(ChatBotRAG.ChatState)
    workflow.add_node("retrieve", self.retrieve_node)
    workflow.add_node("chatbot", self.chatbot_node)
    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "chatbot")
    workflow.add_edge("chatbot", END)
    app = workflow.compile()
    return app

  def running(self):
    print("RAG Chatbot running. type 'exit' to quit.\n")
    while True:
      user = input("You: ")
      if user.lower() == "exit":
          break
      self.state["messages"].append({"role": "user", "content": user})
      result = self.app.invoke(self.state)
      assistant_message = result["messages"][-1]["content"]
      print("Bot:", assistant_message)

  def predict(self, prompt):
    self.state["messages"].append({"role": "user", "content": prompt})
    result = self.app.invoke(self.state)
    assistant_message = result["messages"][-1]["content"]
    return assistant_message