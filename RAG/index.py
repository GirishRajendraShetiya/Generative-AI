from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import os

# Load the PDF / file > Create chunks by splitting the document > Create vector embeddings for the chunk > Store the embeddings in the vector database

load_dotenv()

pdf_path = Path(__file__).parent / "PROMPTS.pdf"

# Load the file in python program: langchain-community pypdf neeeds to be installed
loader = PyPDFLoader(file_path = pdf_path)
docs = loader.load()  # page by page of the above given PDF

print(docs[1])

# Split the docs into smaller chunks: langchain-text-splitters needs to be installed
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 400  # Used to make overlap between chunks
)

chunks = text_splitter.split_documents(documents = docs)

# Vector embeddings: langchain-openai / langchain-google-genai
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=os.getenv("GEMINI_API_KEY")
)

# To create the embeddings for the chunk and storing it in vector database qdrant: langchain-qdrant
QdrantVectorStore.from_documents(
    documents = chunks,
    embedding = embedding_model,
    url = "http://localhost:6333",
    collection_name = "Learning_RAG"
)

print("Indexing of documents done")
