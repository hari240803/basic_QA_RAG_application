import os


from langchain_aws.embeddings import BedrockEmbeddings
from langchain_aws.chat_models import ChatBedrock
from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores.faiss import FAISS


# -------------------------------------------------------
# BUILD VECTOR DB INDEX
# -------------------------------------------------------
def index():
    # 1. Load PDF
    loader = PyPDFLoader(
        "https://www.upl-ltd.com/images/people/downloads/Leave-Policy-India.pdf"
    )
    documents = loader.load()

    # 2. Split text
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=30
    )
    docs = splitter.split_documents(documents)

    # 3. Bedrock Embeddings
    embeddings = BedrockEmbeddings(
        model_id="amazon.titan-embed-text-v1",
        region_name="us-east-1",
        credentials_profile_name="default"
    )

    # 4. Create vector store
    vectorstore = FAISS.from_documents(docs, embeddings)

    return vectorstore


# -------------------------------------------------------
# LLM
# -------------------------------------------------------
def get_llm():
    return ChatBedrock(
        model="amazon.nova-lite-v1:0",
        model_kwargs={
            "temperature": 0.1,
            "max_tokens": 3000
        }
    )


# -------------------------------------------------------
# RAG QUERY
# -------------------------------------------------------
def rag_response(index, question):
    llm_instance = get_llm()

    # Retrieve relevant chunks
    docs = index.similarity_search(question, k=4)

    context = "\n\n".join([d.page_content for d in docs])

    prompt = f"""
    You are HR Assistant. Use ONLY the following HR policy context.

    CONTEXT:
    {context}

    QUESTION:
    {question}

    ANSWER (short and clear):
    """

    response = llm_instance.invoke([
    {"role": "user", "content": prompt}
    ])
    return response.content
