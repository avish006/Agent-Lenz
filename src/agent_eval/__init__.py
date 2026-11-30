"""Agent Evaluation Package Entry Point."""

def main() -> None:
    print("=" * 70)
    print(" Agent Lenz")
    print("=" * 70)
    print("\nAvailable commands:")
    print("  1. Run full 7-metric evaluation suite:")
    print("     python evaluations/eval_all.py\n")
    print("  2. Run individual metric evaluation:")
    print("     python evaluations/task_completion.py")
    print("     python evaluations/tool_correctness.py")
    print("     python evaluations/answer_correctness.py\n")
    print("  3. Run interactive refund agent CLI:")
    print("     python agent/agent.py\n")
    print("  4. Open the live evaluation dashboard:")
    print("     python -m dashboard.server\n")
    print("  5. Compare the seven fixture cases before and after guardrails:")
    print("     python -m evaluations.refund_benchmark\n")
    print("=" * 70)

if __name__ == "__main__":
    main()
