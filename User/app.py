import streamlit as st
import boto3
import os

## Import faiss
from langchain_community.vectorstores import FAISS

## BEDROCK
from langchain_aws import BedrockEmbeddings, BedrockLLM, ChatBedrock
from langchain_core.prompts import PromptTemplate
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser



BUCKET_NAME = os.getenv("BUCKET_NAME")
s3_client = boto3.client("s3")
folder_path = "/tmp/"
bedrock_client = boto3.client(service_name="bedrock-runtime", region_name="us-east-1")
bedrock_embedding = BedrockEmbeddings(client=bedrock_client, model_id="amazon.titan-embed-text-v1")



def load_index():
    s3_client.download_file(Bucket=BUCKET_NAME, Key="my_faiss.faiss", Filename=f"{folder_path}my_faiss.faiss")
    s3_client.download_file(Bucket=BUCKET_NAME, Key="my_faiss.pkl", Filename=f"{folder_path}my_faiss.pkl")

def get_llm():
    llm = ChatBedrock(
    model_id="anthropic.claude-3-haiku-20240307-v1:0",
    region="us-east-1",
    client=bedrock_client)
    return llm

def get_response(llm, vectorstore, question):

    prompt_template =ChatPromptTemplate.from_template("""

    Human: Please use the given context to provide concise answer to the question
    If you don't know the answer, just say that you don't know , don't try to make up an answer.
    <context>
    {context}
    </context>
    Question: {question}
    Assistant:
    """)

    retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k":5}
        )
    
    prompt = ChatPromptTemplate.from_template(
    """Human: Please use the given context to provide concise answer to the question
    If you don't know the answer, just say that you don't know , don't try to make up an answer.
    <context>.\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}"
    """)

    rag_chain = (
    {
        "context": lambda x: "\n\n".join([
            doc.page_content for doc in retriever.invoke(x["question"])
        ]),
        "question": lambda x: x["question"]
    }
    | prompt
    | llm
    | StrOutputParser()
    )
    response = rag_chain.invoke({"question":question})
    print(response)
    return response




def main():
    st.write("User/Client.")
    load_index()
    dir_list = os.listdir(folder_path)
    
    faiss_index = FAISS.load_local(
        index_name="my_faiss",
        folder_path=folder_path,
        embeddings=bedrock_embedding,
        allow_dangerous_deserialization=True
    )

    st.write("Index is ready")
    question = st.text_input("please ask your question")
    if st.button("Ask question"):
        with st.spinner("Querying..."):
            llm = get_llm()
            st.write(get_response(llm, faiss_index, question)) 
            st.success("Done")


if __name__ == "__main__":
    main()


