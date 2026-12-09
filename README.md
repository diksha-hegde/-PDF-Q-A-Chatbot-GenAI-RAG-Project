A step-by-step Retrieval Augmented Generation (RAG) chatbot that lets you upload any PDF and ask questions about it. Built with Groq + LangChain + ChromaDB + Streamlit.


Quick Setup
# 1. Install dependencies
pip install -r requirements.txt

## 2. Add your Groq API key to .env
   Get free key at: https://console.groq.com/keys

# 3. Run modules one by one (learning path)
llm_connection.py
prompt_template.py
pdf_loader.py    # needs a sample.pdf
vector_database.py  # needs a sample.pdf
rag_chain.py     # needs a sample.pdf

# 4. Run the final app
streamlit run app.py

## Get Your Free API Key
Go to console.groq.com/keys
Sign up / log in
Click "Create API Key"
Copy the key and paste it in your .env file

# How It Works
PDF -> Text Chunks -> Embeddings -> ChromaDB
                                       |
Question -> Embedding -> Similarity Search -> Top Chunks -> LLM (Groq) -> Answer
#### Load the PDF and extract its text
#### Chunk the text with overlap so context isn't lost at boundaries
#### Embed each chunk into a numerical vector
#### Store the vectors in a persistent ChromaDB collection
#### Retrieve the chunks closest in meaning to the user's question
#### Generate an answer with the LLM, restricted to the retrieved context
#### Tech Stack
#### Component	Tool
#### LLM	Groq API
#### Orchestration	LangChain
#### Vector database	ChromaDB
#### Frontend	Streamlit
#### Language	Python
#### Config / secrets	python-dotenv

# Concepts Covered
-Calling an LLM through an API
-Prompt engineering with system messages
-Token limits and why documents must be chunked
-Chunk size and chunk overlap
-Text embeddings
-Semantic (meaning-based) search with a vector database
-Retrieval Augmented Generation
-Reducing hallucinations by grounding answers in retrieved text
-Managing state in Streamlit

