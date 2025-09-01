'''
检索增强生成
'''
import os

from langchain_community.document_loaders import JSONLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
# from langchain_community.embeddings import HuggingFaceEmbeddings
# from langchain_huggingface import HuggingFaceEmbeddings
from langchain.embeddings.base import Embeddings
import torch
from openai import OpenAI

# 知识切片
from transformers import AutoTokenizer, AutoModel

# from transformers import GPT2Tokenizer
# # 加载tokenizer
# tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# 求token数
# def count_tokens(text):
#     # 使用tokenizer计算token数
#     tokens = tokenizer.encode(text)
#     return len(tokens)

def splitter(rag_path):
    # 加载json文件
    loader = JSONLoader(
        file_path=rag_path,
        jq_schema=".[]",
        text_content=False,
        # 以字典为单位切片
        content_key=None
    )
    documents = loader.load()
    # 文本分割器
    # text_splitter = RecursiveCharacterTextSplitter(
    #     chunk_size=1000,
    #     chunk_overlap=200,
    #     length_function=len
    # )
    # splits = text_splitter.split_documents(documents)
    # return splits
    return documents

# 构建向量数据库
# def gen_vectorstore(splits,api_key,base_url):
#     # 嵌入模型
#     embed_model = OpenAIEmbeddings(
#         openai_api_key=api_key,
#         base_url=base_url,
#         model="text-embedding-3-small"
#     )
#     print(embed_model)
#     # test_text = ["This is a test sentence."]
#     # 创建向量数据库
#     vectorstore = Chroma.from_documents(
#         documents=splits,
#         embedding=embed_model,
#         collection_name="openai_embed"
#         # collection_name="deepseek_embed"
#     )
#     # vectorstore = embed_model.embed_documents(splits)
#     print(f"vectorstore = {vectorstore}")
#     # tokens = sum(count_tokens(split["text"]) for split in splits)
#     return vectorstore
def gen_vectorstore(splits, api_key, base_url, model_name):
    embed_model = OpenAIEmbeddings(
        openai_api_key=api_key,
        base_url=base_url,
        model=model_name
    )

    # 分批处理数据
    batch_size = 300  # 每批处理 100 个文档
    vectorstore = None
    for i in range(0, len(splits), batch_size):
        t = i + batch_size
        if i + batch_size > len(splits):
            t = len(splits)
        batch = splits[i:t]
        # print(f"i = {i},i + batch_size = {i + batch_size}")
        if vectorstore is None:
            # print("None")
            vectorstore = Chroma.from_documents(
                documents=batch,
                embedding=embed_model,
                collection_name="openai_embed"
            )
        else:
            # print("add()")
            vectorstore.add_documents(batch)

    return vectorstore

# 通过向量相似度检索和问题相关的文档
def search(vectorstore,query):
    result = vectorstore.similarity_search(query,k=3)
    # print(result)
    # tokens = count_tokens(query)
    return result

# 检索增强生成总流程
# def rag_chain(rag_path:str,query:str,api_key:str,base_url:str):
#     # 加载json文件并知识切片
#     splits = splitter(rag_path)
#     # 构建向量数据库
#     vectorstore = gen_vectorstore(splits,api_key,base_url)
#     # 通过向量数据库检索和问题相关的文档
#     result = search(vectorstore,query)
#     return result

# from dotenv import load_dotenv
# load_dotenv()
# question = "Given an undirected graph:\nNode <0> is connected to node <4>.\nNode <1> is connected to nodes <2>, <3>, <4>.\nNode <2> is connected to node <1>.\nNode <3> is connected to node <1>.\nNode <4> is connected to nodes <0>, <1>.\nFind a maximum matching in the bipartite graph.\nNodes set 1 contains: <0> <1>.\nNodes set 2 contains: <2> <3> <4>.\nAnswer:\n"
# rag_chain("filtered_networkx_reference_edition.json",question,os.environ['API_KEY'],os.environ['BASE_URL'])
