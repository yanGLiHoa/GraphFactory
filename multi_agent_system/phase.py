'''
各个阶段
'''
import json
from abc import ABC,abstractmethod
from agents import *
from typing import Dict
import time

# 抽象阶段类
class Phase(ABC):
    def __init__(self,phase_prompt:str,role_prompt:str):
        self.phase_prompt = phase_prompt
        self.role_prompt = role_prompt
        self.agent = None  # Ensure agent attribute exists in base class

    def __new__(cls, *args, **kwargs):
        if cls is Phase:
            raise TypeError("Phase is an abstract class and cannot be instantiated directly.")
        return super().__new__(cls)

    # 更新环境信息
    @abstractmethod
    def update_chat_env(self, chat_env: Dict, response):
        # Ensure a dictionary is always returned
        return chat_env

    # 生成对话消息
    @abstractmethod
    def generate_messages(self):
        pass

    # 执行该阶段
    def execute(self, problem, chat_env: Dict):
        self.problem = problem
        self.chat_env = chat_env
        self.chat_env['phase_prompt'] = self.phase_prompt
        # 生成消息列表
        messages = self.generate_messages()
        # 和大模型进行对话
        response, flag = self.chatting(messages)
        if flag is not None:
            # 更新环境信息
            chat_env = self.update_chat_env(chat_env, response)
            return response, chat_env
        else:
            chat_env = self.update_chat_env(chat_env, response)
            return response, chat_env

    # 执行对话功能
    def chatting(self,messages):
        response,flag = self.agent.generate_response(messages)
        return response,flag

class Manager(Phase):
    def __init__(self,**kwargs):
        super().__init__(phase_prompt=kwargs.get('phase_prompt'), role_prompt=kwargs.get('role_prompt'))
        # 管理代理实例
        self.agent = ManagerAgent(model_name=kwargs.get('model_name'), api_key=kwargs.get('api_key'), base_url=kwargs.get('base_url'))
        self.original_problem = None
        self.sub_problems = []
        self.solved_problems = {}
        self.current_iteration = 0
        self.max_iterations = 5
        
    def generate_messages(self):
        # 根据当前状态生成不同的消息
        if not self.sub_problems:  # 首次分解问题
            phase_prompt = f"""
Please analyze the following problem. If the problem involves a file (e.g., a .csv file), ensure that your sub-problems explicitly mention using the data from that file. Do not generate generic sub-problems without data context.

Problem: {self.problem}

- If the problem can be solved in a single step (e.g., "calculate shortest path using data from edge.csv"), create only ONE sub-problem that is the original problem itself.
- If the problem is complex, break it down into smaller steps, ensuring each step is tied to the provided data.

IMPORTANT: You must format your response EXACTLY as follows:
SUB_PROBLEMS:
1. [First sub-problem including data context]
2. [Second sub-problem including data context]
...
DEPENDENCIES:
[Describe the dependencies between sub-problems]
"""
        else:  # 检查完成度和决策下一步
            solved_summary = "\n".join([f"Sub-problem {i+1}: {prob}\nSolution: {sol}" 
                                      for i, (prob, sol) in enumerate(self.solved_problems.items())])
            unsolved_problems = [prob for prob in self.sub_problems if prob not in self.solved_problems]
            
            phase_prompt = f"""Original Problem: {self.original_problem}

Sub-problems identified:
{chr(10).join([f"{i+1}. {prob}" for i, prob in enumerate(self.sub_problems)])}

Solved sub-problems:
{solved_summary}

Unsolved sub-problems:
{chr(10).join([f"- {prob}" for prob in unsolved_problems])}

Please analyze and decide:
1. Can we provide a complete answer to the original problem with current solutions?
2. If yes, provide the final integrated answer with format: FINAL_ANSWER: [answer]
3. If no, specify which sub-problem should be solved next with format: NEXT_PROBLEM: [sub-problem]
4. If we need to generate new sub-problems, use format: NEW_SUB_PROBLEMS: [list]
"""

        messages = [
            {"role": "system", "content": self.role_prompt},
            {"role": "user", "content": phase_prompt}
        ]
        return messages
    
    def parse_response(self, response):
        """解析Manager的响应"""
        if "SUB_PROBLEMS:" in response:
            # 解析子问题
            try:
                # 更健壮的解析逻辑
                if "DEPENDENCIES:" in response:
                    sub_problems_section = response.split("SUB_PROBLEMS:")[1].split("DEPENDENCIES:")[0]
                else:
                    # 如果没有DEPENDENCIES部分，取SUB_PROBLEMS之后的所有内容
                    sub_problems_section = response.split("SUB_PROBLEMS:")[1]
                
                self.sub_problems = []
                for line in sub_problems_section.strip().split('\n'):
                    line = line.strip()
                    if line and any(line.startswith(str(i) + '.') for i in range(1, 100)):  # 支持1-99的编号
                        # 找到第一个'.'的位置，提取问题内容
                        dot_index = line.find('.')
                        if dot_index != -1 and dot_index < len(line) - 1:
                            problem = line[dot_index + 1:].strip()
                            if problem:  # 确保问题内容不为空
                                self.sub_problems.append(problem)
                
                if self.sub_problems:  # 确保至少解析到一个问题
                    return "DECOMPOSE", self.sub_problems
                else:
                    return "ERROR", "No valid sub-problems found in response"
            except Exception as e:
                return "ERROR", f"Failed to parse sub-problems: {str(e)}"
                
        elif "FINAL_ANSWER:" in response:
            # 找到最终答案
            try:
                final_answer = response.split("FINAL_ANSWER:")[1].strip()
                return "COMPLETE", final_answer
            except:
                return "ERROR", "Failed to parse final answer"
                
        elif "NEXT_PROBLEM:" in response:
            # 指定下一个要解决的问题
            try:
                next_problem = response.split("NEXT_PROBLEM:")[1].strip()
                return "NEXT", next_problem
            except:
                return "ERROR", "Failed to parse next problem"
                
        elif "NEW_SUB_PROBLEMS:" in response:
            # 需要新的子问题
            try:
                new_problems_section = response.split("NEW_SUB_PROBLEMS:")[1].strip()
                new_problems = [p.strip() for p in new_problems_section.split('\n') if p.strip()]
                self.sub_problems.extend(new_problems)
                return "EXPAND", new_problems
            except:
                return "ERROR", "Failed to parse new sub-problems"
        
        return "CONTINUE", response
    
    def update_chat_env(self, chat_env: Dict, response):
        action_type, content = self.parse_response(response)
        
        chat_env['manager_action'] = action_type
        chat_env['manager_response'] = content
        
        if action_type == "DECOMPOSE":
            chat_env['sub_problems'] = self.sub_problems
            chat_env['whole_flag'] = 'false'  # 需要继续处理
            
        elif action_type == "NEXT":
            chat_env['current_problem'] = content
            chat_env['whole_flag'] = 'false'  # 需要处理子问题
            
        elif action_type == "COMPLETE":
            chat_env['final_answer'] = content
            chat_env['whole_flag'] = 'true'  # 完成
            
        elif action_type == "EXPAND":
            chat_env['new_sub_problems'] = content
            chat_env['whole_flag'] = 'false'  # 需要处理新问题
            
        else:
            chat_env['whole_flag'] = 'false'  # 继续处理
            
        chat_env['process'].append(f"Manager Decision: {response}")
        return chat_env
    
    def add_solved_problem(self, problem, solution):
        """添加已解决的问题和答案"""
        self.solved_problems[problem] = solution
    
    def execute(self, problem, chat_env: Dict):
        self.problem = problem
        self.chat_env = chat_env
        
        # 首次执行时保存原始问题
        if self.original_problem is None:
            self.original_problem = problem
            
        # 检查是否有MAS系统返回的结果需要记录
        if 'current_problem' in chat_env and 'mas_result' in chat_env:
            current_prob = chat_env['current_problem']
            result = chat_env['mas_result']
            self.add_solved_problem(current_prob, result)
            # 清除当前问题标记
            del self.chat_env['current_problem']
            del self.chat_env['mas_result']
       
        self.chat_env['phase_prompt'] = self.phase_prompt
        
        # 生成消息列表
        messages = self.generate_messages()
        # 和大模型进行对话
        response, flag = self.chatting(messages)
        
        # 更新环境信息
        chat_env = self.update_chat_env(chat_env, response)
        
        self.current_iteration += 1
        if self.current_iteration >= self.max_iterations:
            chat_env['whole_flag'] = 'true'  # 强制结束
            
        return response, chat_env

    def chatting(self, messages):
        response, flag = self.agent.generate_response(messages)
        return response, flag 
    
# 搜索阶段
class Search(Phase):
    # def __init__(self,phase_prompt:str,role_prompt:str,rag_path:str,model_name:str,api_key:str,base_url:Optional[str]=None):
    def __init__(self,**kwargs):
        super().__init__(phase_prompt=kwargs.get('phase_prompt'),role_prompt=kwargs.get('role_prompt'))
        # 搜索代理实例
        self.agent = SearchAgent(rag_path=kwargs.get('rag_path'),memory_path=kwargs.get('memory_path'),model_name=kwargs.get('model_name'),api_key=kwargs.get('api_key'),base_url=kwargs.get('base_url'),vectorstore=kwargs.get('vectorstore'))

    # 生成对话消息
    def generate_messages(self):
        # 构建消息列表
        messages = [
            {"role":"system","content":self.role_prompt},
            {"role":"user","content":self.problem}
        ]
        # 返回生成的消息列表和环境信息
        return messages

    # 更新环境信息
    def update_chat_env(self,chat_env:Dict,search_result:str,experience:str,flag):
        chat_env['search_result'] = search_result
        search_result = "\n".join(map(str, search_result))
        process = "By referring to the API documentation of the NetworkX library, it was determined that this API interface is required to solve the graph reasoning task:" + search_result
        # chat_env['process'].append(search_result)
        chat_env['process'].append(process)
        # chat_env['tokens'] += tokens
        if flag:
            # 如果找到了相关经验
            chat_env['experience'] = experience
            experience = "\n".join(map(str,experience))
            process = "By recalling similar graph reasoning tasks I have worked on before, I found the following related problems that can help solve this issue:" + experience
            # chat_env['process'].append(experience)
            chat_env['process'].append(process)
        else:
            # 如果没找到相关经验
            chat_env['experience'] = "Sorry, there is no relevant experience available for reference.\n"
        return chat_env

    # 执行该阶段
    def execute(self, problem, chat_env: Dict):
        self.problem = problem
        self.chat_env = chat_env
        self.chat_env['phase_prompt'] = self.phase_prompt
        # 生成消息列表
        messages = self.generate_messages()
        # 和大模型进行对话
        knowledge,experience,flag = self.chatting(messages)
        chat_env = self.update_chat_env(chat_env,knowledge,experience,flag)
        return knowledge,chat_env

    # 执行对话功能
    def chatting(self,messages):
        knowledge,experience,flag = self.agent.generate_response(messages)
        return knowledge,experience,flag

# 编码阶段
class Coding(Phase):
    def __init__(self,**kwargs):
        super().__init__(kwargs.get('phase_prompt'),kwargs.get('role_prompt'))
        # self.problem = problem
        self.search_result = kwargs.get('search_result')
        # 编码代理实例
        self.agent = CodeAgent(kwargs.get('model_name'),kwargs.get('api_key'),kwargs.get('base_url'))

    # 生成对话消息
    def generate_messages(self):
        # 消融search
        # self.chat_env['experience'] = ""
        phase_prompt = self.phase_prompt.format(
            search_result=self.search_result,
            experience=self.chat_env['experience'],
            problem = self.problem
        )
        # 构建消息列表
        messages = [
            {"role":"system","content":self.role_prompt},
            {"role":"user","content":phase_prompt}
        ]
        # 返回生成的消息列表
        return messages

    # 更新环境信息
    def update_chat_env(self,chat_env:Dict,code):
        chat_env['code'] = code
        # chat_env['process'].append(code)
        return chat_env

class Execution(Phase):
    def __init__(self,**kwargs):
        super().__init__(kwargs.get('phase_prompt'),kwargs.get('role_prompt'))
        # 编码代理实例
        self.agent = ExecuteAgent(kwargs.get('model_name'),kwargs.get('api_key'),kwargs.get('base_url'))

    # 执行对话功能
    def chatting(self, messages):
        response, flag = self.agent.generate_response(messages,self.chat_env)
        # 是否执行成功
        self.flag = flag
        return response, flag

    def generate_messages(self):
        # 构建消息列表
        messages = [
            {"role":"system","content":self.role_prompt}
        ]
        # 返回生成的消息列表
        return messages

    def update_chat_env(self,chat_env:Dict,response):
        chat_env['flag'] = self.flag
        if self.flag:
            #如果代码成功执行了
            chat_env['result'] = response
        chat_env['process'].append(response)
        return chat_env

class Reasoning(Phase):
    def __init__(self,**kwargs):
        super().__init__(kwargs.get('phase_prompt'),kwargs.get('role_prompt'))
        # 推理代理实例
        self.agent = ReasoningAgent(kwargs.get('model_name'),kwargs.get('api_key'),kwargs.get('base_url'))

    def generate_messages(self):
        # 构建提示词
        phase_prompt = self.phase_prompt.format(
            problem=self.problem
        )
        # 构建消息列表
        messages = [
            {"role":"system","content":self.role_prompt},
            {"role":"user","content":phase_prompt}
        ]
        # 返回生成的消息列表
        return messages

    def update_chat_env(self,chat_env:Dict,response):
        chat_env['process'].append(response)
        # print(response)
        # 解析答案
        # print(response)
        try:
            result = response.strip().split("###answer:")[1].split("###")[0]
        except Exception as e:
            result = e
        chat_env['result'] = result
        return chat_env

class Output(Phase):
    def __init__(self,**kwargs):
        super().__init__(kwargs.get('phase_prompt'),kwargs.get('role_prompt'))
        # 输出代理实例
        self.agent = OutputAgent(kwargs.get('model_name'),kwargs.get('api_key'),kwargs.get('base_url'))
        # 经验文件
        self.memory_path = kwargs.get('memory_path')

    def generate_messages(self):
        process = "\n".join(self.chat_env['process'])
        # 构建提示词
        phase_prompt = self.phase_prompt.format(
            problem=self.problem,
            process=process,
            result=self.chat_env['result']
        )
        # 构建消息列表
        messages = [
            {"role":"system","content":self.role_prompt},
            {"role":"user","content":phase_prompt}
        ]
        # 返回生产的消息列表
        return messages

    # 保存当前问题的解决经验
    def save_experience(self,response):
        # print(f"save experience {self.memory_path}")
        with self.chat_env['lock']:
            try:
                # 读取经验文件中的内容
                with open(self.memory_path,'r',encoding='utf-8') as f:
                    data = json.load(f)
            except:
                # 没有找到相关文件
                data = {}
            # data.append("{question:" + self.problem + "\nresponse:" + response + "}")
            info = {
                "question":self.problem,
                "response":response
            }
            data.append(info)
            try:
                # 将更新后的经验内容重新存回文件
                with open(self.memory_path,'w',encoding='utf-8') as f:
                    json.dump(data,f,ensure_ascii=False,indent=4)
            except:
                print(f"找不到文件{self.memory_path}")

    def update_chat_env(self,chat_env:Dict,response):
        # 保存到经验文件中
        self.save_experience(response)
        return chat_env