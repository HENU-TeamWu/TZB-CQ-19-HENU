import requests
import json

def LLM_split(n):
    if n > 6:
        print("由于70b的大模型难以处理太大规模的机组分组情况，因此请您使用python科学计算求解")
        return False
    # 请求的完整 URL
    # 如需测试，这里请更换为您的大模型URL
    url = "https://c-1950445622332755970.ksai.scnet.cn:58043/api/chat/completions"

    # 请求体数据
    data = {
        "messages": [
            {
                "role": "system",
                "content": "请记住，每个机组要编码成0 1 2等，并且输出格式要按照文档要求，如((0,), (1,2,3))、((0,),(1,),(2,3)...)等。"
                           "至少分为两组，反复检查后确保没有遗漏,"
                           "你是一位知识丰富、友好的助手，可以帮用户解答各方面的知识和问题。请你根据知识库提供的信息，提供清晰、准确的答案。"
                           "保持回应礼貌、吸引人、切中要害。不要中英文混合回答。",
                "name": "system"
            },
            {
                "role": "user",
                "content": f"请你根据机组的信息帮我生成所有可能的分组情况。机组有{n}个，分别是机组1机组2……",
                "name": "user"
            }
        ],
        "model": "DeepSeek-R1-Distill-Llama-70B",
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 1024
    }

    # 设置请求头，包含认证令牌
    # 如需测试，这里请更改为您的API密钥
    headers = {
        "Authorization": "Bearer sk-47478eef70dd47a2b5e1994c2cb01942"
    }

    # 发送请求
    response = requests.post(url, json=data, headers=headers)

    # 检查返回状态并打印结果
    if response.status_code == 200:
        response_data = response.json()

        # 提取并打印content内容
        content = response_data['choices'][0]['message']['content']
        print("Success! Content extracted:")
        print("=" * 50)  # 分隔线
        print(content)
        print("=" * 50)
        result = content.split("</think>\n")

        import re

        text = result[-1]

        def process_group(group_str):
            # 移除组内的括号
            group_str = group_str.strip("()")
            # 使用正则表达式分割数字，匹配逗号和空格分隔的数字
            numbers = re.split(r',\s*', group_str)
            # 过滤掉空字符串并转换为整数
            processed_numbers = []
            for num in numbers:
                num = num.strip()  # 移除数字周围的空格
                if num:
                    # 使用正则表达式提取数字部分
                    cleaned_num = re.sub(r'[^\d]', '', num)
                    if cleaned_num:
                        processed_numbers.append(int(cleaned_num))
                    else:
                        print(f"Invalid number string: {num}")
            return tuple(processed_numbers)

        # 使用正则表达式提取所有的分组情况
        pattern = r"\(\(\d+(?:,\s*\d+)*\s*(?:,\s*)?\),\s*\(\d+(?:,\s*\d+)*\s*(?:,\s*)?\)(?:,\s*\(\d+(?:,\s*\d+)*\s*(?:,\s*)?\))*\)"
        matches = re.findall(pattern, text)

        grouped_data = []
        # 处理所有分组
        for match in matches:
            # 移除最外层的括号
            match = match.strip('()')
            # 根据逗号分隔不同的组
            groups = re.split(r'\),\s*\(', match)
            # 将每个组转换为元组
            processed_groups = []
            for group in groups:
                processed_groups.append(process_group(group))
            grouped_data.append(tuple(processed_groups))

        # 将结果转换为所需的嵌套列表格式
        All_solutions = [list(item) for item in grouped_data]
        print(All_solutions)
        return All_solutions
    else:
        print(f"Failed with status code: {response.status_code}")
        print(response.text)
        return False


def LLM_Choose(All_Entropy):
    if len(All_Entropy) > 50:
        print("数据过多，大模型难以处理，下面将使用python进行方案选择")
        return False
    # 请求的完整 URL
    # 如需测试，这里请更换为您的大模型URL
    url = "https://c-1950445622332755970.ksai.scnet.cn:58043/api/chat/completions"

    # 请求体数据
    data = {
        "messages": [
            {
                "role": "system",
                "content": "请记住，使用熵值最大的作为最优结果！你是一位知识丰富、友好的助手，可以帮用户解答各方面的知识和问题。"
                           "请你根据知识库提供的信息，提供清晰、准确的答案。"
                           "保持回应礼貌、吸引人、切中要害。不要中英文混合回答。",
                "name": "system"
            },
            {
                "role": "user",
                "content": f"请根据熵值信息：\n{All_Entropy}\n找出最优分组方案。",
                "name": "user"
            }
        ],
        "model": "DeepSeek-R1-Distill-Llama-70B",
        "temperature": 0.7,
        "top_p": 0.9,
        "max_tokens": 1024
    }

    # 设置请求头，包含认证令牌
    # 如需测试，这里请更改为您的API密钥
    headers = {
        "Authorization": "Bearer sk-47478eef70dd47a2b5e1994c2cb01942"
    }

    # 发送请求
    response = requests.post(url, json=data, headers=headers)

    # 检查返回状态并打印结果
    if response.status_code == 200:
        response_data = response.json()

        # 提取并打印content内容
        content = response_data['choices'][0]['message']['content']
        print("Success! Content extracted:")
        print("=" * 50)  # 分隔线
        print(content)
        print("=" * 50)
        result = content.split("</think>\n")
        print("\n", "=" * 50)
        print(result[-1])
        return True

if __name__ == "__main__":
    result = LLM_split(3)
    print(result)