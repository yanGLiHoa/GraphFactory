'''
代理
'''
import os
import shutil
from typing import Optional
from model_backend import ModelFactory
import subprocess
import tempfile
from rag_chat import search
from memory_chat import memory_chain

# 代理父类
class Agent():
    def __init__(self,model_name:str,api_key:str,base_url:Optional[str]=None):
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url

        self.model_backend = ModelFactory.create(model_name=self.model_name,api_key=self.api_key,base_url=self.base_url)

    # 生成应答回复
    def generate_response(self,messages):
        pass

# 管理代理
class ManagerAgent(Agent):
    def __init__(self,model_name:str,api_key:str,base_url:Optional[str]=None):
        super().__init__(model_name=model_name,api_key=api_key,base_url=base_url)

    def generate_response(self,messages):
        content = self.model_backend.run(messages=messages)
        return content, None
    
# 查询代理
class SearchAgent(Agent):
    def __init__(self,memory_path:str,rag_path:str,model_name:str,api_key:str,vectorstore,base_url:Optional[str]=None):
        super().__init__(model_name=model_name,api_key=api_key,base_url=base_url)
        self.rag_path = rag_path
        self.memory_path = memory_path
        self.vectorstore = vectorstore
        self.model_name = model_name

    # 返回用于给代码代理的提示词
    def generate_response(self,messages):
        # 最新的问题
        query = messages[-1]['content']
        # 获取知识库中检索到的内容
        # knowledge = rag_chain(rag_path=self.rag_path,query=query,api_key=self.api_key,base_url=self.base_url)
        knowledge = search(vectorstore=self.vectorstore,query=query)
        # 获取经验库中检索到的内容
        experience,flag = memory_chain(
            memory_path=self.memory_path,
            query=query,
            api_key=self.api_key,
            base_url=self.base_url if self.base_url is not None else "",
            model_name=self.model_name
        )
        return knowledge,experience,flag

# 编码代理
class CodeAgent(Agent):
    def __init__(self,model_name:str,api_key:str,base_url:Optional[str]=None):
        super().__init__(model_name=model_name,api_key=api_key,base_url=base_url)

    #返回生成的应答回复
    def generate_response(self,messages):
        # 大模型应答返回的内容
        content = self.model_backend.run(messages=messages)
        # print(content)
        # print("******************************")

        try:
            # 提取代码内容
            if content is not None:
                content = content.strip().split("```python\n")[1].split("\n```")[0]
                flag = True
                return content,flag
            else:
                raise ValueError("Content is None")
        except:
            # 提取代码失败
            content = f"Warning: Content does not contain a valid Python code block. Full content: {content}"
            flag = False
            return content,flag

# 执行代理
class ExecuteAgent(Agent):
    def __init__(self,model_name:str,api_key:str,base_url:Optional[str]=None):
        super().__init__(model_name=model_name,api_key=api_key,base_url=base_url)

    # 执行代码
    def execute_code(self,code):
        # 使用沙箱环境执行该代码
        # 创建临时文件
        # with tempfile.NamedTemporaryFile(mode='w',suffix=".py",delete=False) as f:
        #     f.write(code)
        #     temp_file_path = f.name

        with tempfile.TemporaryDirectory() as temp_dir:
            # 写入临时代码文件
            temp_file_path = os.path.join(temp_dir, "main.py")
            with open(temp_file_path, 'w') as f:
                f.write(code)

            # 拷贝 tools.py 到临时目录
            shutil.copy("tools.py", os.path.join(temp_dir, "tools.py"))

            try:
                # 在新进程中执行代码
                result = subprocess.run(
                    ['python',temp_file_path],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    cwd=temp_dir
                )
                # 删除临时文件
                os.unlink(temp_file_path)
                # 返回执行结果
                if result.returncode == 0:
                    # 执行成功
                    flag = True
                    return result.stdout,flag
                else:
                    # 执行失败
                    flag = False
                    return f"STDERR:{result.stderr}",flag
            except subprocess.TimeoutExpired:
                # 执行失败
                flag = False
                return f"Execution timed out",flag
            except Exception as e:
                # 执行失败
                flag = False
                return f"Execution failed:{str(e)}",flag

    # 修复代码中的问题
    def fix_code(self,code,error,phase_prompt,messages):
        # 生成提示词
        phase_prompt = phase_prompt.format(
            code=code,
            error_message=error
        )
        # 生成消息队列
        messages.append({"role":"user","content":phase_prompt})
        # 大模型应答返回的内容
        content = self.model_backend.run(messages=messages)
        try:
            # 提取代码内容
            if content is not None:
                content = content.strip().split("```python\n")[1].split("\n```")[0]
                flag = True
                return content,flag
            else:
                raise ValueError("Content is None")
        except:
            # 提取代码失败
            content = f"Warning: Content does not contain a valid Python code block. Full content: {content}"
            flag = False
            return content,flag

    # 执行代码，返回执行结果
    def generate_response(self,messages,chat_env):
        # code = messages[-1].get("content")
        # code = str(code)
        code = chat_env['code']
        # 执行提取到的代码并获取执行结果
        result,flag = self.execute_code(code)
        # 执行次数
        cnt = 1
        # 上一次执行失败且执行次数没超过3次
        while flag == False and cnt < 3:
            # 修复代码中的问题
            code,flag = self.fix_code(code,result,chat_env['phase_prompt'],messages)
            # 执行提取到的代码并获取执行结果
            result,flag = self.execute_code(code)
            # 执行一次
            cnt += 1
        if flag:
            # 如果执行成功了
            result = "After coding, the final code is:" + code + "\nAfter executing the code, the result is:" + result + "\n"
        else:
            result = "The code execution failed, switching to the Reasoning Agent.\n"
        return result,flag

class ReasoningAgent(Agent):
    def __init__(self,model_name:str,api_key:str,base_url:Optional[str]=None):
        super().__init__(model_name=model_name,api_key=api_key,base_url=base_url)

    def generate_response(self,messages):
        # 大模型应答返回的内容
        content = self.model_backend.run(messages=messages)
        return content,None

class OutputAgent(Agent):
    def __init__(self,model_name:str,api_key:str,base_url:Optional[str]=None):
        super().__init__(model_name=model_name,api_key=api_key,base_url=base_url)

    def generate_response(self,messages):
        content = self.model_backend.run(messages=messages)
        return content, None