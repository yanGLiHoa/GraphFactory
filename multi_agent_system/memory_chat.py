'''
检索增强生成
'''
import os

from langchain_community.document_loaders import JSONLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.vectorstores import FAISS

# 设定最低相似度总和
threshold = 0.85

# 知识切片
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
#         base_url=base_url
#         # model="text-embedding-3-small"
#     )
#     # 创建向量数据库
#     vectorstore = Chroma.from_documents(
#         documents=splits,
#         embedding=embed_model,
#         collection_name="openai_embed"
#     )
#     return vectorstore
def gen_vectorstore(splits, api_key, base_url, model_name):
    batch_size = 300
    embed_model = OpenAIEmbeddings(
        openai_api_key=api_key,
        base_url=base_url,
        model=model_name
    )

    # 新建索引
    vectorstore = None
    for i in range(0, len(splits), batch_size):
        batch = splits[i:i + batch_size]
        if vectorstore is None:
            vectorstore = FAISS.from_documents(batch, embed_model)
        else:
            # 正确的方式：先创建临时索引，然后合并
            temp_store = FAISS.from_documents(batch, embed_model)
            vectorstore.merge_from(temp_store)  # 这里传入的是FAISS对象，不是numpy数组

    vectorstore.save_local("faiss_index_2")
    return vectorstore

# 通过向量相似度检索和问题相关的文档
def search(vectorstore,query):
    result = vectorstore.similarity_search_with_score(query,k=1)
    # print(result)
    return result

# 检索增强生成总流程
def memory_chain(memory_path:str,query:str,api_key:str,base_url:str,model_name:str):
    # 加载json文件并知识切片
    splits = splitter(memory_path)
    # 构建向量数据库
    vectorstore = gen_vectorstore(splits,api_key,base_url,model_name)
    # 通过向量数据库检索和问题相关的文档
    result = search(vectorstore,query)
    flag = True
    similarity_scores = []
    # 统计检索结果的相似度
    for doc,score in result:
        similarity_scores.append(score)
    # 如果找不到相似度达标的检索结果
    if max(similarity_scores) < threshold:
        flag = False

    return result,flag

# from dotenv import load_dotenv
# load_dotenv()
# question = "Given an undirected graph:\nNode <0> is connected to node <4>.\nNode <1> is connected to nodes <2>, <3>, <4>.\nNode <2> is connected to node <1>.\nNode <3> is connected to node <1>.\nNode <4> is connected to nodes <0>, <1>.\nFind a maximum matching in the bipartite graph.\nNodes set 1 contains: <0> <1>.\nNodes set 2 contains: <2> <3> <4>.\nAnswer:\n"
# result,flag = memory_chain("memory.json",question,os.environ['API_KEY'],os.environ['BASE_URL'])
# print(result,flag)