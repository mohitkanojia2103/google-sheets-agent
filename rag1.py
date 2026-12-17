from pathlib import Path
from dotenv import load_dotenv
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore
from openai import OpenAI


load_dotenv()
API_KEY = os.getenv("OPENROUTER_API_KEY")

pdf_name = "splaytree-note.pdf"
pdf_path = Path(__file__).parent / pdf_name

loader = PyPDFLoader(file_path=pdf_path)
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 200
)

split_docs = text_splitter.split_documents(documents=docs)

embedder = OpenAIEmbeddings(
    model="text-embedding-3-large",
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY
)

# vector_store = QdrantVectorStore.from_documents(
#     documents=[],
#     url="http://localhost:6333",
#     collection_name="learning_langchain",
#     embedding=embedder
# )

# vector_store.add_documents(documents=split_docs)

print("ingestion done")

# retrieval part
retriever = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="learning_langchain",
    embedding=embedder
)

relevant_chunks = retriever.similarity_search(
    query="What is Balance theorem of splay tree"
)

SYSTEM_PROMPT = f"""
    YOU ARE AN EXPERT AI ASSISTANT EXPERT IN DATA STRUCTURES AND ALGORITHMS AND ALSO EXPERT IN RESOLVING QUERIES RELATED TO IT.

    RESOLVE THE USER QUERY BASED ON THE GIVEN CONTEXT

    CONTEXT:
    {relevant_chunks}
"""

client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key=API_KEY,
)

messages = [
    {"role":"system","content":SYSTEM_PROMPT}
]


while True:
    user_query = input('>')
    messages.append({"role":"user","content":user_query})

    response = client.chat.completions.create(

        model="meta/muse-ember-1.1:free",
        # response_format={"type":"json_object"},
        messages=messages
        # stream=True,

    )

    ouput = response.choices[0].message.content
    print(ouput)
    messages.append({"role":"assistant","content":ouput})
