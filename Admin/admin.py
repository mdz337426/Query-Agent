import boto3
import streamlit as st
import os
import uuid

## s3 client
s3_client = boto3.client("s3")
BUCKET_NAME = os.getenv("BUCKET_NAME")


## BEDROCK
from langchain_aws import BedrockEmbeddings

## text splitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

## Pdf loader
from langchain_community.document_loaders import PyPDFLoader

## Import faiss
from langchain_community.vectorstores import FAISS

bedrock_client = boto3.client(service_name="bedrock-runtime", region_name="us-east-1")
bedrock_embedding = BedrockEmbeddings(client=bedrock_client, model_id="amazon.titan-embed-text-v1")

def get_uuid():
    return str(uuid.uuid4())


def split_text(pages, chunk_size, chunk_overlap):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    docs = text_splitter.split_documents(pages)
    return docs

## Create vector store
def create_vector_store(request_id,documents):
    vectorstore_faiss = FAISS.from_documents(documents, bedrock_embedding)
    file_name = f"{request_id}.bin"
    folder_path = "/tmp/"
    vectorstore_faiss.save_local(index_name=file_name,folder_path=folder_path )

    ## Upload to s3 bucket
    s3_client.upload_file(Filename=folder_path+'/'+file_name+".faiss", Bucket = BUCKET_NAME, Key = "my_faiss.faiss")
    s3_client.upload_file(Filename=folder_path+'/'+file_name+".pkl", Bucket = BUCKET_NAME, Key = "my_faiss.pkl")

    return True



## main method

def main():
    st.write("Admin site")
    uploaded_file = st.file_uploader("Choose a file", "pdf")
    if uploaded_file is not None:
        request_id = get_uuid()
        st.write(f"Requiest Id:{request_id}")
        saved_file_name = f"{request_id}.pdf"
        with open(saved_file_name, mode="wb") as w:
            w.write(uploaded_file.getvalue())
        
        loader = PyPDFLoader(saved_file_name)
        pages = loader.load_and_split()
        st.write(f"Total pages: {len(pages)}")

        splitted_docs = split_text(pages, 1000, 200)
        st.write(f"Splitted Docs length: {len(splitted_docs)}")
        st.write("==========================")
        st.write("Creating vector store")
        result = create_vector_store(request_id, splitted_docs)

        if result:
            st.write("vector store created successfully")
        else:
            st.write("error check logs")      


if __name__ == "__main__":
    main()