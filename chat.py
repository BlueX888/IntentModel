"""
自由聊天脚本 - 不限制模型回答，用于测试模型能力
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="与模型自由对话（不限制输出）")
    parser.add_argument(
        "--model_path",
        type=str,
        default="./output/final_model",
        help="模型路径",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=256,
        help="最大生成 token 数（默认 256）",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="生成温度（0-1，越高越随机）",
    )
    parser.add_argument(
        "--top_p",
        type=float,
        default=0.9,
        help="Top-p 采样参数",
    )
    return parser.parse_args()


def load_model(model_path: str):
    """加载模型和分词器"""
    print(f"正在加载模型: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        padding_side="left",
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()

    print(f"模型加载完成，参数量: {model.num_parameters():,}")
    return model, tokenizer


def build_chat_prompt(history: list, user_input: str) -> str:
    """
    构建聊天 prompt（ChatML 格式）

    Args:
        history: 对话历史 [(user, assistant), ...]
        user_input: 当前用户输入
    """
    prompt = "<|im_start|>system\n你是一个有帮助的AI助手。<|im_end|>\n"

    # 添加历史对话
    for user_msg, assistant_msg in history:
        prompt += f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        prompt += f"<|im_start|>assistant\n{assistant_msg}<|im_end|>\n"

    # 添加当前用户输入
    prompt += f"<|im_start|>user\n{user_input}<|im_end|>\n"
    prompt += "<|im_start|>assistant\n"

    return prompt


def generate_response(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> str:
    """生成回复"""
    device = next(model.parameters()).device

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # 只取新生成的部分
    input_length = inputs["input_ids"].shape[1]
    new_tokens = outputs[0][input_length:]
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)

    # 清理结尾的特殊标记
    if "<|im_end|>" in response:
        response = response.split("<|im_end|>")[0]

    return response.strip()


def main():
    """主函数"""
    args = parse_args()

    model, tokenizer = load_model(args.model_path)

    print("\n" + "=" * 60)
    print("自由聊天模式 - 测试模型能力")
    print("=" * 60)
    print("命令:")
    print("  /clear - 清空对话历史")
    print("  /params - 显示当前生成参数")
    print("  q/quit/exit - 退出")
    print("=" * 60 + "\n")

    history = []

    while True:
        try:
            user_input = input("你: ").strip()

            if not user_input:
                continue

            # 处理命令
            if user_input.lower() in ["q", "quit", "exit"]:
                print("再见！")
                break

            if user_input == "/clear":
                history = []
                print("对话历史已清空\n")
                continue

            if user_input == "/params":
                print(f"max_new_tokens: {args.max_new_tokens}")
                print(f"temperature: {args.temperature}")
                print(f"top_p: {args.top_p}\n")
                continue

            # 构建 prompt 并生成回复
            prompt = build_chat_prompt(history, user_input)
            response = generate_response(
                model,
                tokenizer,
                prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
            )

            print(f"模型: {response}\n")

            # 保存到历史（最多保留最近 5 轮）
            history.append((user_input, response))
            if len(history) > 5:
                history = history[-5:]

        except KeyboardInterrupt:
            print("\n再见！")
            break


if __name__ == "__main__":
    main()
