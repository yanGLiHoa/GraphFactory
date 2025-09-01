'''
模型的后端处理
'''

from abc import ABC,abstractmethod
from typing import Optional
from openai import OpenAI

max_tokens = 300000

# 抽象出一个通用接口，使模型具有更好的扩展性
class ModelBackend(ABC):
    @abstractmethod
    def run(self,*args,**kwargs):
        '''
        抽象方法
        传入query，运行模型
        :param args:
        :param kwargs:
        :return:
        '''
        pass

# OpenAI的大模型接口
class OpenAIModel(ModelBackend):
    def __init__(self,model_name:str,api_key:str,base_url:Optional[str]=None):
        super().__init__()
        self.model_name = model_name
        self.api_key = api_key
        self.base_url = base_url

    # 获取传入信息的token数
    # def get_num_tokens(self,messages):
    #     encoding = tiktoken.encoding_for_model(self.model_name)
    #     num_tokens = 0
    #     for message in messages:
    #         for key,value in message.items():
    #             num_tokens += len(encoding.encode(value))
    #     return num_tokens

    def run(self,**kwargs):
        if self.base_url is not None:
            client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )
        else:
            client = OpenAI(
                api_key=self.api_key
            )
        # print(f"api_key = {self.api_key}")
        # print(f"base_url = {self.base_url}")
        # print(f"model_name = {self.model_name}")
        messages = kwargs.get('messages')
        model_name = kwargs.get('model_name')
        # 超过了允许的token限制
        # if self.get_num_tokens(messages) > max_tokens:
        #     print("截断消息,截断前消息token数为" + self.get_num_tokens(messages))
        #     messages = messages[-1]
        response = client.chat.completions.create(
            model=self.model_name,
            messages=messages
            # **kwargs
        )
        # print(response)
        # 返回的是应答内容字符串
        # return response.choices[0].message.content,response['usage']['total_tokens']
        return response.choices[0].message.content

# 创建模型实例的工厂类
class ModelFactory:
    @staticmethod
    def create(model_name:str,api_key:str,base_url:Optional[str]=None) -> ModelBackend:
        model_class = OpenAIModel
        # model_class = OllamaModel
        model = model_class(model_name,api_key,base_url)
        #返回创建的唯一模型
        return model