#!/usr/bin/env python3
"""
Multi-Agent Orchestrator 交互式演示
用法: python scripts/cli_demo.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv()

from src.orchestrator.supervisor import Supervisor


def main():
    print("=" * 60)
    print("🤖 Multi-Agent Orchestrator 演示")
    print("=" * 60)
    print("输入问题，智能体将自主规划并执行。输入 q 退出。\n")

    supervisor = Supervisor()

    example_tasks = [
        "计算 2^10 + sqrt(100) 的结果",
        "搜索一下当前最新的 LLM 技术进展",
        "分析一下：从 1 累加到 100 的和是多少？",
    ]

    print("💬 快速体验:\n")
    for i, t in enumerate(example_tasks, 1):
        print(f"  [{i}] {t}")

    print("\n" + "-" * 60)

    while True:
        try:
            user_input = input("\n🧑 你的任务: ").strip()
            if not user_input:
                continue
            if user_input.lower() == "q":
                break

            if user_input.isdigit() and 1 <= int(user_input) <= len(example_tasks):
                task = example_tasks[int(user_input) - 1]
            else:
                task = user_input

            print(f"\n⏳ 执行中...\n")
            result = supervisor.execute(task, verbose=True)

            print(f"\n✅ 回答: {result['answer']}")
            print(f"📊 执行步数: {result.get('steps_count', 0)}")
            print("\n" + "-" * 60)

        except KeyboardInterrupt:
            print("\n\n👋 再见！")
            break


if __name__ == "__main__":
    main()
