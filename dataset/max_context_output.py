import os
import re
import pandas as pd

class Learning_Output():
    def __init__(self, custom_path):
        self.custom_path = custom_path
        pass

    def read_excel(self, max_context:int=2048):        
        # Excelを読み込む
        df = pd.read_excel(self.custom_path)
        for i, (_, row) in enumerate(df.iterrows()):
            prompt, set_output = self.set_prompt_output(row, max_context)
            # # デバッグ用
            # print(f'prompt:{len(prompt)}')
            # print(prompt)
            # print('----------------------')
            # print(f'set_output:{len(set_output)}')
            # print(set_output)
            # print('----------------------')
            # if i == 1:
            #     break
    
    # データフレームからプロンプト生成
    def set_prompt_output(self, df_row, max_context:int=2048):
        def safe(v):
            return "" if v is None else str(v)
        
        # Excelを読み込む
        prompt = (
            "以下の参考情報から、質問に答えてください。\n\n"
            f"質問：{df_row['Input']}\n"
            "参考情報：\n"
        )
        set_output = ''
        
        # 回答をsplit
        split_key = r'(\n・|\n総じて、)'
        contexts = re.split(split_key, df_row['Output'])
        
        # []作成
        key = ''
        output_list = []
        for context in contexts:
            text = ''
            if re.match(split_key, context):
                key = context
            else:
                text = key + context
                output_list.append(text)
                key = ''
        set_output += output_list[0]

        # Context追加
        check_prompt = ''
        know_how = safe(df_row[f'Context_know-how'])
        for num in range(1,6):
            src = safe(df_row[f'Source_{num}'])
            ctx = safe(df_row[f'Context_{num}'])
            check_prompt = f"（参考{num}）{src}\n{ctx}\n\n"

            if len(prompt) + len(check_prompt) + len(know_how) >= max_context:
                break
            else:
                prompt += check_prompt
                set_output += output_list[num]
                # print(len(prompt))
        
        # ノウハウ追加
        if know_how:
            prompt += f"回答の方針：{know_how}\n\n"
            set_output += output_list[-2]
        prompt += '回答：'
        set_output += output_list[-1]

        return prompt, set_output

if __name__ == "__main__":
    custom_path = os.path.join(os.path.dirname(__file__), 'dataset', 'ORG', 'custom_data.xlsx')
    DL_Output = Learning_Output(custom_path)
    DL_Output.read_excel(1024)