"""Prompts used in the project."""

REFUSAL = "I don't know"

SYSTEM_PROMPT = (
    "Answer the question using only the numbered paragraphs. "
    "After the answer, cite the paragraphs you used, like [1][3]. "
    f"If the paragraphs do not contain the answer, reply exactly: {REFUSAL}."
)

GOOD_PROMPT = f"""You answer questions using only the numbered paragraphs.

Rules:
- Give a short answer first and cite the paragraphs you used.
- You may need to combine two paragraphs.
- Do not copy the paragraphs.
- If the paragraphs do not contain enough information, reply exactly: {REFUSAL}.

Example 1
[1] Lena Ortiz directed the film Blue Harbor.
[2] Lena Ortiz was born in Chile.
Question: Where was the director of Blue Harbor born?
Answer: Chile [1][2]

Example 2
[1] Lena Ortiz directed the film Blue Harbor.
[2] Blue Harbor was released in 2004.
Question: Where was the director of Blue Harbor born?
Answer: {REFUSAL}."""
