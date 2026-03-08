import json
import pandas as pd
import ollama
import agent
import config


JUDGE_PROMPT = """You are an expert evaluator assessing the quality of an AI assistant's answer compared to a reference answer.

Question: {question}

Reference answer: {reference}

Agent answer: {agent_answer}

Decide if the agent's answer is correct or not based on the reference answer.
The agent's answer does not need to be identical to the reference, but it must contain the key facts and not contradict the reference.

Respond with a JSON object only, no extra text, in this exact format:
{{
  "correct": <true or false>,
  "reasoning": "<one sentence explanation>"
}}"""


def judge(question: str, reference: str, agent_answer: str) -> dict:
    prompt = JUDGE_PROMPT.format(
        question=question,
        reference=reference,
        agent_answer=agent_answer
    )

    response = ollama.chat(
        model=config.LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0}
    )

    raw = response["message"]["content"].strip()

    if raw.startswith("```"):
        lines = raw.split("\n")
        lines = [l for l in lines if not l.startswith("```")]
        raw = "\n".join(lines).strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {
            "correct": False,
            "reasoning": f"Failed to parse judge response: {raw[:200]}"
        }


def run_evaluation(csv_path: str = "qa_pairs.csv", output_path: str = "evaluation_results.csv"):
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} QA pairs\n")

    results = []

    for _, row in df.iterrows():
        qa_id = row["id"]
        paper = row["paper"]
        question = row["question"]
        reference = row["answer"]
        source_file = f"pdf{paper}.pdf"

        print(f"[{qa_id}/{len(df)}] Paper: {source_file} | Question: {question[:60]}...")

        # get agent answer with fresh history per question
        result = agent.run(question, history=[])
        agent_answer = result["answer"]
        mode = result["mode"]
        sources = result["sources"]

        # judge the answer
        scores = judge(question, reference, agent_answer)

        results.append({
            "id": qa_id,
            "paper": source_file,
            "question": question,
            "reference_answer": reference,
            "agent_answer": agent_answer,
            "mode": mode,
            "sources_retrieved": ", ".join(sources),
            "correct": scores.get("correct", False),
            "reasoning": scores.get("reasoning", "")
        })

        print(f"  Mode: {mode} | Correct: {scores.get('correct', False)}")
        print(f"  Reasoning: {scores.get('reasoning', '')}\n")

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_path, index=False)

    print("\n=== EVALUATION SUMMARY ===")
    print(f"Total questions: {len(results_df)}")
    print(f"RETRIEVE mode:   {(results_df['mode'] == 'RETRIEVE').sum()}")
    print(f"DIRECT mode:     {(results_df['mode'] == 'DIRECT').sum()}")
    correct_count = results_df["correct"].sum()
    total = len(results_df)
    print(f"\nCorrect answers: {correct_count}/{total}")
    print(f"Accuracy:        {correct_count / total * 100:.1f}%")
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    run_evaluation()