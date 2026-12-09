import warnings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_chroma import Chroma 

warnings.filterwarnings("ignore")

pdf_path = "Datascience&BigDatanotes.pdf.pdf"
loader = PyPDFLoader (pdf_path)

pages = loader.load()
print("Total pages:", len(pages))
print(pages[0])

text_splitter=RecursiveCharacterTextSplitter(
    chunk_size = 10000,
    chunk_overlap = 200,
    length_function = len,
    is_separator_regex = False
)
chunks = text_splitter.split_documents(pages)
print(f"Created {len(chunks)} chunks from {len(pages)} pages\n")


embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)
sample_embedding = embeddings.embed_query("Hello world")

persist_directory="./Chroma_db"

vector_store= Chroma.from_documents(
    documents = chunks,
    embedding=embeddings,
    persist_directory=persist_directory,
    collection_name="pdf_collection"
)
import os
print(f"stored{len(chunks)} chunks in chromadb!")
print(f"data saved to :{os.path.abspath(persist_directory)}")
print(f"   (This data survives script restarts!)\n")

query = "What is data Science?"

print(f" Searching for: \"{query}\"\n")

results = vector_store.similarity_search(query, k=3)

for i, doc in enumerate(results, 1):
    print(f" Result {i} (Page {doc.metadata.get('page', '?')}):")
    print(f"   {doc.page_content[:200]}...")
    print()

print("="*50)
print(" BONUS: Loading existing database (no re-processing)...\n")

existing_store = Chroma(
    persist_directory=persist_directory,
    embedding_function=embeddings,
    collection_name="pdf_collection"
)

results2 = existing_store.similarity_search("Attention", k=1)
if results2:
    print(f" Found from existing DB (Page {results2[0].metadata.get('page', '?')}):")
    print(f"   {results2[0].page_content[:250]}...")

