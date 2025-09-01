from main import get_response

question = input("----------请输入图论问题----------\n问题：")
print("解答中，请稍等。")
response = get_response(question)
print(response)