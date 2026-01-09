"""
推理脚本 - 使用训练好的模型进行意图识别
"""

import argparse
import json
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import build_prompt_for_inference


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="意图识别推理")

    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="训练好的模型路径",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="要识别的文本（单条推理）",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default=None,
        help="输入文件路径（批量推理，每行一条文本或 JSONL 格式）",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=None,
        help="输出文件路径（批量推理时使用）",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="交互式推理模式",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=5,
        help="生成的最大 token 数",
    )

    return parser.parse_args()


class IntentClassifier:
    """意图分类器"""

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        max_new_tokens: int = 5,
    ):
        """
        初始化分类器

        Args:
            model_path: 模型路径
            device: 设备（auto, cuda, cpu）
            max_new_tokens: 最大生成 token 数
        """
        self.max_new_tokens = max_new_tokens

        print(f"加载模型: {model_path}")

        # 加载分词器
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            padding_side="left",
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # 加载模型
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto" if device is None else device,
        )
        self.model.eval()

        self.device = next(self.model.parameters()).device
        print(f"模型已加载到设备: {self.device}")

    def predict(self, text: str) -> dict:
        """
        对单条文本进行预测

        Args:
            text: 用户输入文本

        Returns:
            包含预测结果的字典
        """
        # 构建 prompt
        prompt = build_prompt_for_inference(text)

        # 分词
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        ).to(self.device)

        # 生成
        with torch.no_grad():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # 解码输出
        input_length = inputs["input_ids"].shape[1]
        new_tokens = generated[0][input_length:]
        output_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        # 提取标签
        label = self._extract_label(output_text)

        return {
            "text": text,
            "prediction": label,
            "label_name": "生成游戏" if label == 1 else "不生成游戏" if label == 0 else "未知",
            "raw_output": output_text,
        }

    def predict_batch(self, texts: List[str], batch_size: int = 16) -> List[dict]:
        """
        批量预测

        Args:
            texts: 文本列表
            batch_size: batch size

        Returns:
            预测结果列表
        """
        results = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            prompts = [build_prompt_for_inference(t) for t in batch_texts]

            # 分词
            inputs = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(self.device)

            # 生成
            with torch.no_grad():
                generated = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )

            # 解码输出
            input_length = inputs["input_ids"].shape[1]
            for j, gen in enumerate(generated):
                new_tokens = gen[input_length:]
                output_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                label = self._extract_label(output_text)

                results.append({
                    "text": batch_texts[j],
                    "prediction": label,
                    "label_name": "生成游戏" if label == 1 else "不生成游戏" if label == 0 else "未知",
                    "raw_output": output_text,
                })

        return results

    def _extract_label(self, output: str) -> int:
        """从输出中提取标签"""
        output = output.strip()

        if output.startswith("1"):
            return 1
        elif output.startswith("0"):
            return 0

        for char in output:
            if char == "1":
                return 1
            elif char == "0":
                return 0

        return -1


def run_single_prediction(classifier: IntentClassifier, text: str):
    """运行单条预测"""
    result = classifier.predict(text)

    print("\n" + "=" * 50)
    print("推理结果")
    print("=" * 50)
    print(f"输入文本: {result['text']}")
    print(f"预测标签: {result['prediction']} ({result['label_name']})")
    print(f"原始输出: {result['raw_output']}")
    print("=" * 50)


def run_interactive_mode(classifier: IntentClassifier):
    """运行交互式模式"""
    print("\n" + "=" * 50)
    print("交互式意图识别模式")
    print("输入文本进行识别，输入 'quit' 或 'exit' 退出")
    print("=" * 50)

    while True:
        try:
            text = input("\n请输入文本: ").strip()

            if text.lower() in ["quit", "exit", "q"]:
                print("再见！")
                break

            if not text:
                print("输入不能为空，请重新输入")
                continue

            result = classifier.predict(text)

            print(f"\n预测结果: {result['prediction']} ({result['label_name']})")
            print(f"原始输出: {result['raw_output']}")

        except KeyboardInterrupt:
            print("\n\n再见！")
            break
        except Exception as e:
            print(f"发生错误: {e}")


def run_batch_prediction(
    classifier: IntentClassifier,
    input_file: str,
    output_file: Optional[str] = None,
):
    """运行批量预测"""
    # 读取输入文件
    texts = []
    with open(input_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # 尝试解析为 JSON
            try:
                item = json.loads(line)
                if isinstance(item, dict) and "text" in item:
                    texts.append(item["text"])
                else:
                    texts.append(line)
            except json.JSONDecodeError:
                texts.append(line)

    print(f"加载了 {len(texts)} 条待预测文本")

    # 批量预测
    results = classifier.predict_batch(texts)

    # 统计结果
    label_counts = {0: 0, 1: 0, -1: 0}
    for r in results:
        label_counts[r["prediction"]] = label_counts.get(r["prediction"], 0) + 1

    print("\n" + "=" * 50)
    print("批量预测完成")
    print("=" * 50)
    print(f"总数: {len(results)}")
    print(f"预测为 0 (不生成游戏): {label_counts.get(0, 0)}")
    print(f"预测为 1 (生成游戏): {label_counts.get(1, 0)}")
    if label_counts.get(-1, 0) > 0:
        print(f"无法解析: {label_counts.get(-1, 0)}")

    # 保存结果
    if output_file:
        with open(output_file, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n结果已保存到: {output_file}")
    else:
        # 打印前 10 条结果
        print("\n前 10 条结果:")
        for i, r in enumerate(results[:10]):
            print(f"  [{i+1}] {r['text'][:30]}... -> {r['prediction']} ({r['label_name']})")


def main():
    """主函数"""
    args = parse_args()

    # 加载分类器
    classifier = IntentClassifier(
        model_path=args.model_path,
        max_new_tokens=args.max_new_tokens,
    )

    # 根据参数选择运行模式
    if args.text:
        # 单条推理
        run_single_prediction(classifier, args.text)

    elif args.input_file:
        # 批量推理
        run_batch_prediction(classifier, args.input_file, args.output_file)

    elif args.interactive:
        # 交互式推理
        run_interactive_mode(classifier)

    else:
        # 默认进入交互模式
        print("未指定输入，进入交互式模式...")
        run_interactive_mode(classifier)


if __name__ == "__main__":
    main()
