import os
import re
import sys
import yaml
import torch
import argparse

from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

class Merge_Model():
    def __init__(self):
        # コマンドライン引数の解析
        parser = argparse.ArgumentParser(description="Merge_Model")
        parser.add_argument("--paramdate", type=str,
                            default=None,
                            help="動作テストパラメータ日付(YYYYMMDD形式（未指定時は最新日付）)")
        parser.add_argument("--config_num", type=int,
                            default=None,
                            help="動作テストパラメータ番号（複数設定時）")
        parser.add_argument("--model_name", type=str,
                            default=None,
                            help="動作テストモデル名（未指定時は最新モデル）")
        args = parser.parse_args()

        # 引数の保存
        self.paramdate = args.paramdate
        self.config_num = args.config_num
        self.model_name = args.model_name

        # path
        self.base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.config_path = os.path.join(self.base_path, "config")
        
        # 学習日を確認
        if self.paramdate is not None:
            if not re.fullmatch(r"\d{8}", self.paramdate):
                print("paramdateはYYYYMMDD形式で指定してください。")
                sys.exit(1)
        else:
            paramdates = [d for d in os.listdir(self.config_path) if os.path.isdir(os.path.join(self.config_path, d))]
            paramdates = sorted([d for d in paramdates if self.is_valid_date_folder(d)])
            if not paramdates:
                print("configフォルダ内にパラメータ日付のフォルダが存在しません。")
                sys.exit(1)
            self.paramdate = paramdates[-1]
            print("paramdateが指定されていません。最新のパラメータ日付を自動選択します。")
            print(f"最新のパラメータ日付を自動選択: {self.paramdate}")

        # config_numの形式チェック
        if self.config_num is not None:
            if not isinstance(self.config_num, int) or self.config_num < 1:
                print("config_numは1以上の整数で指定してください。")
                sys.exit(1)
        else:
            self.config_num = 1
            print("config_numが指定されていません。1を自動設定します。")

        # config確認
        self.output_path = os.path.join(self.base_path, "model", self.paramdate, f"train{self.config_num}")

    #日付フォルダかどうかチェック(自動選択用)
    def is_valid_date_folder(self, name: str) -> bool:
        """フォルダ名がYYYYMMDD形式かをチェック"""
        return bool(re.fullmatch(r"\d{8}", name))
    
    # パラメータとモデルパスの取得
    def load_pathset(self):
        # configフォルダ内のパラメータ日付を取得する
        config_path = self.config_path
        
        # 動作実行日を確認
        if self.paramdate is not None:
            paramdate = self.paramdate
            print(f"指定されたパラメータ日付: {paramdate}")
        else:
            paramdates = [d for d in os.listdir(config_path) if os.path.isdir(os.path.join(config_path, d))]
            paramdates = sorted([d for d in paramdates if self.is_valid_date_folder(d)])
            if not paramdates:
                print("configフォルダ内にパラメータ日付のフォルダが存在しません。")
                sys.exit(1)
            paramdate = paramdates[-1]
            print(f"最新のパラメータ日付を自動選択: {paramdate}")

        # configファイルの読み込み確認
        config_path = os.path.join(config_path, paramdate, f"param_set_{self.config_num}.yaml")
        if not os.path.isfile(config_path):
            print(f"指定されたパラメータファイルが存在しません: {config_path}")
            sys.exit(1)

        # モデルパスの設定
        model_path = os.path.join(self.base_path, "model", paramdate, f"train{self.config_num}")
        if self.model_name is not None:
            model_name = self.model_name
            print(f"指定されたモデル名: {model_name}")
            model_path = os.path.join(model_path, model_name)
            if not os.path.isdir(model_path):
                print(f"指定されたモデルフォルダが存在しません: {model_path}")
                sys.exit(1)
        else:
            model_names = [d for d in os.listdir(model_path) if os.path.isdir(os.path.join(model_path, d))]
            model_names = sorted([d for d in model_names])
            model_name = ""
            for model_dir in model_names:
                if model_dir == "SFT":
                    model_name = model_dir
            if model_name == "":
                model_name = model_names[-1]
            print(f"最新のモデル名を自動選択: {model_name}")

        return config_path, model_path, f"{paramdate}_train{self.config_num}_{model_name}"

    # LoRAモデルをマージ
    def Merge_LoRA(self, Model_Name:str, Learn_Model:str):
        # # 通常版
        # base_model = AutoModelForCausalLM.from_pretrained(
        #     Model_Name,
        #     torch_dtype="auto",
        #     device_map="auto"
        # )

        # model = PeftModel.from_pretrained(
        #     base_model,
        #     Learn_Model
        # )

        # CPU版（時間はかかるが、動作するはず）
        print("Loading base model (FP32 on CPU)...")
        base_model = AutoModelForCausalLM.from_pretrained(
            Model_Name,
            torch_dtype=torch.float16,
            device_map="cpu",
            low_cpu_mem_usage=True
        )

        print("Loading LoRA...")
        model = PeftModel.from_pretrained(
            base_model,
            Learn_Model,
            device_map="cpu"
        )

        print("Merging LoRA...")
        model = model.merge_and_unload()
        print("Checking NaN...")
        for name, param in model.named_parameters():
            param.data = torch.clamp(param.data, -1e3, 1e3)
            if torch.isnan(param).any():
                # print("NaN before merge:", name)
                print(f"[WARNING] NaN detected in {name}")
                param.data = torch.nan_to_num(param.data)
        
        print("Converting to FP16...")
        model = model.to(torch.bfloat16)
        
        Merge_Name = Model_Name.split("/")[-1]
        Merge_Name = os.path.join(self.output_path, f"Merged-{Merge_Name}")
        
        print("Saving model...")
        model.save_pretrained(
            Merge_Name,
            safe_serialization=True
        )

        print("Done.")
        return Merge_Name

    # トークナイザーをマージ
    def Merge_Tokenizer(self, Model_Name:str):
        tokenizer = AutoTokenizer.from_pretrained(Model_Name)
        Merge_Name = Model_Name.split("/")[-1]
        Merge_Name = os.path.join(self.output_path, f"Merged-{Merge_Name}")
        tokenizer.save_pretrained(Merge_Name)

    def main(self):
        config_path, Learn_Model, model_name = self.load_pathset()
        cfg = load_config(config_path)
        Model_Name = cfg['model']['name']
        # print(Model_Name)
        # print(Learn_Model)

        Merge_Name = self.Merge_LoRA(Model_Name,Learn_Model)
        self.Merge_Tokenizer(Model_Name)

        print(Merge_Name)

if __name__ == "__main__":
    merge = Merge_Model()
    print()
    merge.main()
