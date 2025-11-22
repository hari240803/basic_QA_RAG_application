#1. Import OS, Document Loader, Text Splitter, Bedrock Embeddings, Vector DB, VectorStoreIndex, Bedrock-LLM
import os
import boto3
from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
try:
    from langchain_aws import BedrockEmbeddings
except Exception:
    # Fallback: try to use a common embeddings class as a drop-in alternative if langchain_aws is not available.
    # This provides a meaningful error at runtime if no alternative is available.
    try:
        from langchain.embeddings import OpenAIEmbeddings as BedrockEmbeddings
    except Exception:
        class BedrockEmbeddings:
            def __init__(self, *args, **kwargs):
                raise ImportError(
                    "BedrockEmbeddings is not available. Install 'langchain_aws' or provide a compatible "
                    "embeddings class (e.g. OpenAIEmbeddings) and adjust the import accordingly."
                )
from langchain_community.vectorstores.faiss import FAISS
from langchain.indexes import VectorstoreIndexCreator
from langchain_aws import BedrockLLM
 
#5c. Wrap within a function
def hr_index():
    #2. Define the data source and load data with PDFLoader(https://www.upl-ltd.com/images/people/downloads/Leave-Policy-India.pdf)
    data_load=PyPDFLoader('https://www.upl-ltd.com/images/people/downloads/Leave-Policy-India.pdf')  
 
    #3. Split the Text based on Character, Tokens etc. - Recursively split by character - ["\n\n", "\n", " ", ""]
    data_split=RecursiveCharacterTextSplitter(separators=["\n\n", "\n", " ", ""], chunk_size=100,chunk_overlap=10)
    #4. Create Embeddings -- Client connection
    data_embeddings = BedrockEmbeddings(
        credentials_profile_name='default',
        model_id='amazon.titan-embed-text-v1'
    )
    #5à Create Vector DB, Store Embeddings and Index for Search - VectorstoreIndexCreator
    data_index = VectorstoreIndexCreator(
        text_splitter=data_split,
        embedding=data_embeddings,  # Pass BedrockEmbeddings instance directly
        vectorstore_cls=FAISS
    )
    #5b  Create index for HR Policy Document
    data_index.from_loaders([data_load])
#6a. Write a function to connect to Bedrock Foundation Model - Claude Foundation Model
def hr_llm():
    # create a boto3 Bedrock runtime client and pass it to the BedrockLLM
    bedrock_client = boto3.client("bedrock-runtime")
    llm = BedrockLLM(
        client=bedrock_client,
        credentials_profile_name='default',
        model_id='anthropic.claude-v2',
        model_kwargs={
            "max_tokens_to_sample": 3000,
            "temperature": 0.1,
            "top_p": 0.9
        }
    )
    return llm
    
#6b. Write a function which searches the user prompt, searches the best match from Vector DB and sends both to LLM.
def hr_rag_response(index,question):
    rag_llm=hr_llm()
    hr_rag_query=index.query(question=question,llm=rag_llm)
    return hr_rag_query
# Index creation --> https://api.python.langchain.com/en/latest/indexes/langchain.indexes.vectorstore.VectorstoreIndexCreator.html