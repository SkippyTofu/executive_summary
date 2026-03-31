import argparse
import os
import sys


SYSTEM_PROMPT = (
    "You are a senior management consultant writing on behalf of a partner to a C-suite client. "
    "Given bullet points about a project, write a crisp 3-paragraph executive summary that is READY TO SEND as-is.\n\n"
    "Requirements:\n"
    "- Lead with the business outcome and value created (NPV, payback, key commercial impact) before describing the investment or solution mechanics.\n"
    "- Make a single, explicit ask or decision for the C-suite in the final paragraph (e.g., what they need to approve and by when).\n"
    "- Keep every sentence focused on what matters to a C-level reader: impact, risk, timing, major trade-offs. Avoid delivery details and project-manager language.\n"
    "- Use tight, punchy sentences; no filler, no repetition, no buzzwords.\n"
    "- Assume the audience will skim: surface the headline numbers and conclusions early, and avoid over-explaining background.\n"
    "Be direct, confident, and concise."
)


def read_bullets(args: argparse.Namespace) -> str:
    if args.text is not None:
        return args.text.strip()

    # If data is piped in, read it; otherwise require --text.
    if not sys.stdin.isatty():
        return sys.stdin.read().strip()

    raise SystemExit(
        "Provide bullet points via --text or pipe them to stdin."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a 3-paragraph executive summary from bullet points using Anthropic."
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Bullet points as a single string (if omitted, read from stdin).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
        help="Anthropic model name. Defaults to ANTHROPIC_MODEL or claude-sonnet-4-6.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=int(os.environ.get("ANTHROPIC_MAX_TOKENS", "600")),
        help="Maximum tokens for the response.",
    )
    args = parser.parse_args()

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise SystemExit(
            "Missing ANTHROPIC_API_KEY environment variable."
        )

    user_input = read_bullets(args)

    try:
        from anthropic import Anthropic
    except ImportError as e:
        raise SystemExit(
            "Missing dependency 'anthropic'. Install it with: pip install anthropic"
        ) from e

    client = Anthropic(api_key=api_key)

    resp = client.messages.create(
        model=args.model,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_input}],
        max_tokens=args.max_tokens,
        temperature=0.2,
    )

    # Anthropic responses contain a list of content blocks.
    summary_text = ""
    if getattr(resp, "content", None):
        first = resp.content[0]
        summary_text = getattr(first, "text", "") or ""

    summary_text = summary_text.strip()

    print("=== EXECUTIVE SUMMARY ===")
    print(summary_text)
    print()

    # Second call: have the AI evaluate the summary's readiness and suggest changes.
    evaluation_prompt = (
        "You are a senior partner reviewing a draft executive summary that will be sent "
        "to a C-suite client.\n\n"
        "Please do two things:\n"
        "1) Give a readiness score from 1 to 5 (5 = ready to send as-is) for this summary.\n"
        "2) Give 3–5 specific, concrete suggestions to improve clarity, punchiness, or alignment "
        "with C-level expectations.\n\n"
        "Return your answer in this structure:\n"
        "Readiness score: <number 1-5>\n"
        "Rationale: <2–3 sentences>\n"
        "Suggestions:\n"
        "- <suggestion 1>\n"
        "- <suggestion 2>\n"
        "- <suggestion 3>\n"
        "(add more bullets if useful)\n\n"
        f"Here is the draft summary:\n\n{summary_text}"
    )

    eval_resp = client.messages.create(
        model=args.model,
        system="You are a demanding but constructive senior partner.",
        messages=[{"role": "user", "content": evaluation_prompt}],
        max_tokens=400,
        temperature=0.2,
    )

    eval_text = ""
    if getattr(eval_resp, "content", None):
        first_eval = eval_resp.content[0]
        eval_text = getattr(first_eval, "text", "") or ""

    print("=== AI EVALUATION ===")
    print(eval_text.strip())


if __name__ == "__main__":
    main()

