from dotenv import load_dotenv
import os
from src.helper import load_pdf_file, filter_to_minial_docs, text_split, download_embeddings
from pinecone import Pinecone, ServerlessSpec  
from langchain_pinecone import PineconeVectorStore

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
# os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

# Load PDF Data
extracted_data = load_pdf_file(data='data/')
# Filter and Split
filter_data = filter_to_minial_docs(extracted_data)
text_chunks = text_split(filter_data)

# Download embeddings
embeddings = download_embeddings()

# Create Pinecone client
pc = Pinecone(api_key=PINECONE_API_KEY)

index_name = "medibot"

if not pc.has_index(index_name):
    pc.create_index(
        name=index_name,
        dimension=384,          # Dimension of the embedding
        metric="cosine",        # Cosine similarity
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index(index_name)


# Store vectors
docsearch = PineconeVectorStore.from_documents(
    documents=text_chunks,
    embedding=embeddings,
    index_name=index_name
)