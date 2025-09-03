'''
执行整体任务链
'''
import importlib
import json
from typing import Optional
from rag_chat import splitter,gen_vectorstore
import time

class ChatChain_MAS:
    def __init__(self,
                 user_prompt:dict,
                 system_prompt:dict,
                 chat_chain:dict,

                 question:str,
                 # model_name:str,
                 # api_key:str,
                 rag_path:str,
                 memory_path:str,
                 vectorstore,
                 # openai_api_key,
                 # openai_base_url:Optional[str]=None,
                 # base_url:Optional[str]=None
                 chat_env:dict,
                 phases:dict,
                 ):
        self.question = question
        # self.model_name = model_name
        # self.api_key = api_key
        # self.openai_api_key = openai_api_key
        # self.openai_base_url = openai_base_url
        # self.base_url = base_url
        self.rag_path = rag_path
        self.memory_path = memory_path
        # 加载json文件并知识切片
        # splits = splitter(rag_path)
        # 构建向量数据库
        # vectorstore = gen_vectorstore(splits, api_key, openai_base_url)

        # 保存任务链
        self.chat_chain = chat_chain
        self.phases=phases
        self.chat_env=chat_env
        # 导入阶段模块
        self.phase_module = importlib.import_module("phase")
    # 执行单个阶段
    def execute_step(self,phase,query):
        # 检查阶段是否在阶段字典中
        if phase in self.phases:
            response,self.chat_env = self.phases[phase].execute(query,self.chat_env)
            return response
        else:
            return f"Phase '{phase}' is not yet implemented in ChatChain.json"

    # 执行整个链
    def execute_chain(self,lock):
        self.chat_env['lock'] = lock
        # 测试only reasoning
        # self.chat_env['flag'] = False
        for phase in self.chat_chain['chain']:
            # if phase['phase']=='Manager':
            #     continue
            # if phase['phase'] == 'Output':
            #     break
            # 代码如果已经执行成功了
            if phase['phase'] == 'Reasoning' and self.chat_env['flag'] == True:
                # print("Using code")
                continue
            lock.acquire()
            # if phase['phase'] == 'Reasoning':
            #     print(phase['phase'])
            lock.release()
            # print(phase['phase'])
            # start_time = time.time()
            # 依次执行每个阶段
            try:
                response = self.execute_step(phase["phase"],self.question)
            except Exception as e:
                lock.acquire()
                print(f"【{phase}】There was a small error:{e}")
                response = "INCORRECT"
                lock.release()
                # response = ""
                break
            # end_time = time.time()
            # print(f"执行时间为：{end_time - start_time}")
            # print(response)
        # print([type(item) for item in self.chat_env['process']])
        return response,self.chat_env

class ChatChain:
    def __init__(self,
                 user_prompt_path:str,
                 system_prompt_path:str,
                 chat_chain_path:str,
                 chat_chain_path2:str,
                 question:str,
                 # model_name:str,
                 # api_key:str,
                 rag_path:str,
                 memory_path:str,
                 vectorstore
                 # openai_api_key,
                 # openai_base_url:Optional[str]=None,
                 # base_url:Optional[str]=None
                 ):
        # 获取用户和系统提示词模板
        with open(user_prompt_path,'r',encoding="utf8") as f:
            self.user_prompt = json.load(f)
        with open(system_prompt_path,'r',encoding="utf8") as f:
            self.system_prompt = json.load(f)
        # 获取任务链
        with open(chat_chain_path,'r',encoding="utf8") as f:
            self.chat_chain = json.load(f)
            self.chain = self.chat_chain["chain"]
        
        with open(chat_chain_path2,'r',encoding="utf8") as f:
            self.chat_chain2 = json.load(f)
            self.chain2 = self.chat_chain2["chain"]
        
        self.question = question
        # self.model_name = model_name
        # self.api_key = api_key
        # self.openai_api_key = openai_api_key
        # self.openai_base_url = openai_base_url
        # self.base_url = base_url
        self.rag_path = rag_path
        self.memory_path = memory_path
        self.vectorstore = vectorstore

        # 环境信息
        self.chat_env = {}
        self.chat_env['process'] = []
        self.result = ""

        # 加载json文件并知识切片
        # splits = splitter(rag_path)
        # 构建向量数据库
        # vectorstore = gen_vectorstore(splits, api_key, openai_base_url)

        # 导入阶段模块
        self.phase_module = importlib.import_module("phase")
        # 存储所有阶段信息
        self.phases = dict()

        for phase in self.user_prompt:
            if phase == "Convert":
                continue
            
            assistant_role_name = self.user_prompt[phase]['assistant_role_name']
            phase_prompt = self.user_prompt[phase]['phase_prompt']
            api_key = self.user_prompt[phase]['api_key']
            model_name = self.user_prompt[phase]['model_name']
            base_url = self.user_prompt[phase]['base_url']
            # 获取阶段类
            phase_class = getattr(self.phase_module,phase)
            # 创建阶段实例
            phase_instance = phase_class(
                phase_prompt=str(phase_prompt),
                role_prompt=str(self.system_prompt[assistant_role_name]),
                # model_name=self.model_name,
                # api_key=self.api_key,
                # base_url=self.base_url,
                model_name=model_name,
                api_key=api_key,
                base_url=base_url,
                rag_path=self.rag_path,
                memory_path=self.memory_path,
                vectorstore=vectorstore
                # openai_api_key=self.openai_api_key,
                # openai_base_url=self.openai_base_url
                # problem=self.question
            )
            self.phases[phase] = phase_instance
        
        self.MAS = ChatChain_MAS(
            user_prompt=self.user_prompt,
            system_prompt=self.system_prompt,
            chat_chain=self.chat_chain,
            question=question,
            rag_path=self.rag_path,
            memory_path=self.memory_path,
            vectorstore=self.vectorstore,
            chat_env=self.chat_env,
            phases=self.phases
        )
        self.chat_env['whole_flag']='false'
    def execute_chain(self, lock):
        """执行管理者控制的多智能体系统"""
        self.chat_env['whole_flag'] = 'false'
        iteration_count = 0
        max_iterations = 10
        
        # 首次执行Manager来分解问题
        response, self.chat_env = self.phases['Manager'].execute(self.question, self.chat_env)
        
        while self.chat_env['whole_flag'] == 'false' and iteration_count < max_iterations:
            manager_action = self.chat_env.get('manager_action', 'CONTINUE')
            
            if manager_action == "DECOMPOSE":
                # Manager已经分解了问题，开始处理第一个子问题
                sub_problems = self.chat_env.get('sub_problems', [])
                if sub_problems:
                    # 设置当前要解决的问题为第一个子问题
                    self.chat_env['current_problem'] = sub_problems[0]
                    lock.acquire()
                    print(f"处理子问题: {sub_problems[0]}")
                    self.result += f"处理子问题: {sub_problems[0]}\n"
                    lock.release()
                    
            elif manager_action == "NEXT":
                # Manager指定了下一个要解决的问题
                current_problem = self.chat_env.get('current_problem')
                if current_problem:
                    lock.acquire()
                    print(f"处理子问题: {current_problem}")
                    self.result += f"处理子问题: {current_problem}\n"
                    lock.release()
                    
            elif manager_action == "COMPLETE":
                # Manager认为可以给出最终答案
                final_answer = self.chat_env.get('final_answer')
                lock.acquire()
                print(f"Manager完成分析，最终答案: {final_answer}")
                self.result += f"Manager完成分析，最终答案: {final_answer}\n"
                lock.release()
                break

            # 如果有当前问题需要处理，使用MAS处理子问题
            if 'current_problem' in self.chat_env:
                current_problem = self.chat_env['current_problem']
                
                # 创建临时的ChatChain_MAS来处理子问题
                mas_instance = ChatChain_MAS(
                    user_prompt=self.user_prompt,
                    system_prompt=self.system_prompt,
                    chat_chain=self.chat_chain2,
                    question=current_problem,  # 使用子问题
                    rag_path=self.rag_path,
                    memory_path=self.memory_path,
                    vectorstore=self.vectorstore,
                    chat_env=self.chat_env.copy(),  # 创建环境副本
                    phases=self.phases
                )

                # 执行MAS处理子问题
                mas_result, mas_env = mas_instance.execute_chain(lock)
                
                # 将MAS的结果保存到环境中
                self.chat_env['mas_result'] = mas_result
                self.chat_env['process'].extend(mas_env.get('process', []))
                
                lock.acquire()
                print(f"子问题解决完成: {mas_result}")
                self.result += f"子问题解决完成: {mas_result}\n"
                lock.release()
            
            # 让Manager重新评估情况
            response, self.chat_env = self.phases['Manager'].execute(self.question, self.chat_env)

            iteration_count += 1
            
        if iteration_count >= max_iterations:
            lock.acquire()
            print("达到最大迭代次数，强制结束")
            self.result += "达到最大迭代次数，强制结束\n"
            lock.release()
            self.chat_env['whole_flag'] = 'true'
            
        # return response, self.chat_env
        return self.result
        # response, = MAS.execute_chain(self.lock)
