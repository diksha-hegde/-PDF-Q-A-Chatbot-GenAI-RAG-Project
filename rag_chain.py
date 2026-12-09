from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain

# warnings
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

load_dotenv()
print(" Initializing LLM...")
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)
print(" Loading embedding model...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
pdf_path = "Datascience&BigDatanotes.pdf.pdf"
print(f" Loading PDF: {pdf_path}")
loader = PyPDFLoader(pdf_path)
pages = loader.load()

print(" Chunking the document...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
chunks = text_splitter.split_documents(pages)
print(f"   → {len(chunks)} chunks created")

print(" Storing in ChromaDB...")
vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db",
    collection_name="pdf_collection"
)
print("    Vector store ready!\n")

rag_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a helpful assistant that answers questions based ONLY 
on the provided context from a PDF document.

RULES:
- Answer the question using ONLY the information in the context below
- Be concise and direct in your response
- If the context contains relevant information, provide a clear answer
- Use bullet points for listing multiple items

IMPORTANT: If the answer is NOT in the provided context, strictly say:
"I don't know based on the provided document."
Do NOT make up or assume any information.

CONTEXT:
{context}"""
    ),
    (
        "human",
        "{input}"
    )
])

document_chain = create_stuff_documents_chain(llm, rag_prompt)
retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)
rag_chain = create_retrieval_chain(retriever, document_chain)
print(" RAG Chain is ready!\n")

question1 = "What is the dimension of the embedding vector?"
print(f" Question 1: {question1}\n")
response1 = rag_chain.invoke({"input": question1})
print(f" Answer: {response1['answer']}\n")

print(f" Sources used ({len(response1['context'])} chunks):")
for i, doc in enumerate(response1['context'], 1):
    page_num = doc.metadata.get('page', '?')
    preview = doc.page_content[:100].replace('\n', ' ')
    print(f"   {i}. Page {page_num}: {preview}...")

print("\n" + "="*50)
print(" HALLUCINATION TEST\n")
question2 = "What is the recipe for chocolate cake?"
print(f" Question 2: {question2}\n")
response2 = rag_chain.invoke({"input": question2})

print(f" Answer: {response2['answer']}")
print(f"\n The AI should say 'I don't know' because this isn't in the PDF!")
