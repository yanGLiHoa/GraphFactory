import json
import threading
from rag_chat import *

def get_response(question):
    # 获取用户提示词模板和系统提示词模板
    user_prompt_path = "Prompt/UserPrompt.json"
    system_prompt_path = "Prompt/SystemPrompt.json"

    # 获取任务链
    chat_chain_path = "ChatChain.json"
    chat_chain_path2="ChatChain2.json"
    # 获取知识库文档
    rag_path = "filtered_networkx_reference_edition.json"
    memory_path = "memory.json"

    # 获取用户和系统提示词模板
    with open(user_prompt_path, 'r', encoding="utf8") as f:
        user_prompt = json.load(f)
    openai_api_key = user_prompt['Search']['api_key']
    openai_model_name = user_prompt['Search']['model_name']
    openai_base_url = user_prompt['Search']['base_url']

    # 线程锁
    lock = threading.Lock()

    # 加载json文件并知识切片
    splits = splitter(rag_path)
    # 构建向量数据库
    vectorstore = gen_vectorstore(splits, openai_api_key, openai_base_url,openai_model_name)
    from chat_chain import ChatChain
    chatchain = ChatChain(user_prompt_path=user_prompt_path, system_prompt_path=system_prompt_path,
                          chat_chain_path=chat_chain_path, chat_chain_path2=chat_chain_path2, question=question, rag_path=rag_path,
                          memory_path=memory_path, vectorstore=vectorstore)
    response = chatchain.execute_chain(lock)
    return response

# question = "Given an undirected graph:\nNode <0> is connected to nodes <3> (weight: 7), <5> (weight: 1), <6> (weight: 7), <4> (weight: 7).\nNode <3> is connected to nodes <0> (weight: 7), <5> (weight: 10), <6> (weight: 10), <2> (weight: 1), <1> (weight: 8), <4> (weight: 7).\nNode <5> is connected to nodes <0> (weight: 1), <3> (weight: 10), <6> (weight: 1), <2> (weight: 9), <1> (weight: 9).\nNode <6> is connected to nodes <0> (weight: 7), <3> (weight: 10), <5> (weight: 1), <2> (weight: 2), <1> (weight: 3), <4> (weight: 3).\nNode <4> is connected to nodes <0> (weight: 7), <3> (weight: 7), <6> (weight: 3), <2> (weight: 8), <1> (weight: 1).\nNode <2> is connected to nodes <3> (weight: 1), <5> (weight: 9), <6> (weight: 2), <4> (weight: 8), <1> (weight: 6).\nNode <1> is connected to nodes <3> (weight: 8), <5> (weight: 9), <6> (weight: 3), <4> (weight: 1), <2> (weight: 6).\n\nCalculate the distance of the shortest path from node <1> to node <3>.\nAnswer:\n"
# question = "Given an directed graph:\nNode <0> is connected to nodes <1> (weight: 10), <3> (weight: 30), <4> (weight: 100).\nNode <1> is connected to node <2> (weight: 50).\nNode <2> is connected to node <4> (weight: 10).\nNode <3> is connected to nodes <2> (weight: 20), <4> (weight: 60).\n\nCalculate the distance of the shortest path from node <0> to node <4>.\nAnswer:\n"
# question = "Determine if a smaller graph is present as an exact match within a larger graph. In a directed graph, (i->j) means that node i and node j are connected with a directed edge from node i to node j. Given a graph G and a subgraph G', you need to output Yes or No, indicating whether subgraph G' is present within the directed graph G. Q: The nodes of graph G are numbered from 0 to 26, and the edges are: (0->18) (0->20) (0->7) (0->2) (0->15) (0->6) (0->22) (0->23) (0->26) (0->11) (0->1) (0->25) (0->14) (0->21) (0->8) (1->25) (1->7) (1->4) (1->5) (1->13) (1->10) (1->8) (1->23) (1->16) (1->21) (1->17) (1->3) (1->20) (2->9) (2->3) (2->20) (2->12) (2->25) (2->23) (2->7) (2->24) (2->6) (2->5) (2->16) (2->8) (2->10) (2->21) (2->19) (2->18) (3->22) (3->24) (3->21) (3->19) (3->5) (3->12) (3->18) (3->8) (3->4) (4->26) (4->19) (4->6) (4->20) (4->21) (4->22) (4->7) (4->10) (4->15) (4->14) (4->11) (4->23) (4->18) (4->9) (4->12) (5->8) (5->23) (5->16) (5->11) (5->7) (5->15) (5->12) (5->24) (5->18) (5->21) (5->10) (5->9) (5->19) (5->17) (5->20) (5->6) (6->11) (6->17) (6->24) (6->16) (6->12) (6->14) (6->19) (6->9) (6->23) (6->10) (7->24) (7->13) (7->11) (7->15) (7->20) (7->26) (7->8) (7->22) (7->12) (7->21) (8->15) (8->16) (8->25) (8->9) (8->24) (8->12) (8->11) (8->19) (8->13) (9->24) (9->19) (9->21) (9->18) (9->23) (9->22) (9->20) (9->26) (9->10) (9->14) (10->18) (10->15) (10->22) (10->12) (10->20) (10->26) (10->16) (10->14) (10->19) (10->21) (11->24) (11->19) (11->14) (11->25) (11->15) (11->23) (11->17) (11->26) (12->22) (12->26) (12->18) (12->19) (12->16) (12->23) (12->13) (13->25) (13->26) (13->16) (13->15) (13->21) (13->24) (13->23) (14->20) (14->21) (14->23) (14->17) (14->22) (14->25) (14->16) (14->24) (15->18) (15->19) (15->21) (15->24) (15->23) (16->19) (16->21) (16->17) (16->18) (16->26) (16->25) (17->25) (17->23) (17->24) (17->20) (18->23) (18->24) (18->19) (18->21) (19->21) (19->23) (20->22) (20->24) (21->26) (21->24) (21->22) (21->25) (22->25) (22->26) (22->23) (23->25) (23->24) (24->25) (25->26). The nodes of subgraph G' are numbered from a to l, and the edges are: (a->g) (a->h) (a->j) (a->d) (a->b) (a->i) (b->l) (b->i) (c->g) (c->d) (d->e) (d->h) (d->i) (e->g) (e->j) (f->j) (g->k) (h->j) (j->k). Is subgraph G' present within graph G as a direct substructure?"
# question ="Given a directed graph with the following nodes and edges:\n\nNodes:\nNode 0\nNode 1\nNode 2\nNode 3\nNode 4\n\nEdges:\nNode 0 is connected to nodes 1 and 3.\nNode 1 is connected to nodes 2 and 3.\nNode 2 is connected to nodes 3 and 4.\nNode 4 is connected to nodes 3 and 0.\n\nCalculate the shortest path from node 0 to node 4."
# question="Determine if a smaller graph is present as an exact match within a larger graph. In a directed graph, (i->j) means that node i and node j are connected with a directed edge from node i to node j. Given a graph G and a subgraph G', you need to output Yes or No, indicating whether subgraph G' is present within the directed graph G. Q: The nodes of graph G are numbered from 0 to 27, and the edges are: (0->1) (0->8) (0->27) (0->11) (0->10) (0->7) (0->9) (0->21) (0->15) (0->3) (1->7) (1->22) (1->24) (1->2) (1->6) (1->14) (1->21) (1->18) (1->8) (1->12) (2->3) (2->6) (2->13) (2->5) (2->27) (2->7) (2->4) (2->23) (2->24) (2->10) (2->25) (3->9) (3->16) (3->21) (3->18) (3->22) (3->23) (3->6) (3->24) (3->27) (3->17) (3->8) (4->9) (4->14) (4->8) (4->6) (4->26) (4->17) (4->12) (5->26) (5->19) (5->10) (5->24) (5->12) (5->18) (5->17) (6->16) (6->13) (6->22) (6->25) (6->20) (6->8) (6->24) (6->19) (6->11) (7->25) (7->18) (7->8) (7->20) (7->19) (7->23) (8->19) (8->16) (8->25) (8->26) (8->13) (8->27) (8->12) (8->10) (8->21) (8->23) (9->18) (9->11) (9->21) (9->26) (9->27) (9->24) (9->16) (9->10) (9->15) (9->25) (10->18) (10->27) (10->12) (11->18) (11->25) (11->13) (11->24) (12->20) (12->26) (12->19) (12->22) (12->18) (12->14) (12->15) (13->18) (13->25) (13->26) (13->27) (13->15) (13->14) (13->23) (13->17) (14->27) (14->18) (14->15) (14->20) (14->19) (14->17) (14->16) (15->19) (15->21) (15->25) (15->22) (16->25) (16->27) (16->20) (16->23) (17->27) (17->23) (17->21) (18->25) (18->21) (18->26) (19->20) (19->26) (19->24) (20->26) (20->22) (20->23) (21->25) (21->24) (21->26) (21->27) (22->23) (22->27) (23->25) (24->26) (24->27) (24->25) (26->27). The nodes of subgraph G' are numbered from a to l, and the edges are: (a->e) (a->f) (b->k) (c->k) (c->h) (d->g) (d->h) (d->j) (e->i) (e->l) (f->j) (f->i) (f->h) (g->k) (h->i) (h->j) (i->j). Is subgraph G' present within graph G as a direct substructure?"
# response = get_response(question)
# print(response)