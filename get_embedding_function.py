import os

from dotenv import load_dotenv
from langchain_ollama import OllamaEmbeddings
# from langchain_community.embeddings.bedrock import BedrockEmbeddings

load_dotenv()


def get_embedding_function():
    # embeddings = BedrockEmbeddings(
    #     credentials_profile_name="default", region_name="us-east-1"
    # )
    model_name = os.getenv("EMBEDDING_MODEL_NAME", "nomic-embed-text")
    embeddings = OllamaEmbeddings(model=model_name)
    return embeddings
