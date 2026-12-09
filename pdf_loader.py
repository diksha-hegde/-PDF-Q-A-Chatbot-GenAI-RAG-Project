import os

print(os.getcwd())
print(os.listdir())
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import warnings
warnings.filterwarnings("ignore")

pdf_path = "Datascience&BigDatanotes.pdf.pdf"
loader = PyPDFLoader (pdf_path)

pages = loader.load()
print("Total pages:", len(pages))
print(pages[0])

total_character=sum(len(page.page_content) for page in pages)
estimated_tokens= total_character//4

print(f"\n Total character present in the pdf:{total_character:,}")
print(f"\n so Estimated token are :{estimated_tokens:,}")

text_splitter=RecursiveCharacterTextSplitter(
    chunk_size = 10000,
    chunk_overlap = 300,
    length_function = len,
    is_separator_regex = False
)
chunks = text_splitter.split_documents(pages)
print(chunks[0].page_content)
if len(chunks)>=2:
    print(f" End part of the chunk 1:...{chunks[0].page_content[-100:]}")
    print(f" start part of the chunk 1:...{chunks[1].page_content[:100]}")
