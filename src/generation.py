"""Generation: answer a question from retrieved chunks, citing textbook pages.

Try it from the project folder:  python -m src.generation "What is regression testing?"
"""

import sys

from langchain_openai import ChatOpenAI # chat model
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

from src import config
from src.retrieval import load_vector_store, retrieve

load_dotenv()

# 1. turning the retrieved chunks into text for the prompt
def format_context(results):
    """Label each chunk with its source number and page, best match first"""
    parts = []
    for i, (doc, score) in enumerate(results, 1):
        parts.append(f"[Source {i} | p. {doc.metadata['page_label']}]\n{doc.page_content}")
    return "\n\n".join(parts)

def pages_of(results):
    """The pages of the retrieved chunks, in score order, without repeats"""
    pages = []
    for doc, score in results:
        page = doc.metadata["page_label"]
        if page not in pages:
            pages.append(page)
    return pages

# 2. filling in the prompt template
def build_messages(question, context):
    """Put the context and question into prompt.txt, as one user message"""
    template = config.PROMPT_PATH.read_text(encoding="utf-8")
    prompt = template.format(context=context, question=question)
    return [HumanMessage(content=prompt)]

# 3. estimating the cost and asking before calling the model
def estimate_cost(messages):
    """Estimated input tokens and the most this call could cost (USD)"""
    est_input_tokens = len(messages[0].content) // 4  # rule of thumb: ~4 characters per token
    est_cost = (est_input_tokens * config.CHAT_PRICE_INPUT_PER_1M_TOKENS
                + config.CHAT_MAX_TOKENS * config.CHAT_PRICE_OUTPUT_PER_1M_TOKENS) / 1_000_000
    return est_input_tokens, est_cost

def confirm_cost(estimate):
    """Print the estimated cost of this answer and ask y/N"""
    est_input_tokens, est_cost = estimate
    print(f"About to ask {config.CHAT_MODEL}: ~{est_input_tokens:,} input tokens, "
          f"at most ~${est_cost:.5f}")
    answer = input("Continue? [y/N] ").strip().lower()
    return answer == "y"

def actual_cost(usage):
    """Cost in USD from the token counts the model reports"""
    return (usage["input_tokens"] * config.CHAT_PRICE_INPUT_PER_1M_TOKENS
            + usage["output_tokens"] * config.CHAT_PRICE_OUTPUT_PER_1M_TOKENS) / 1_000_000

# 4. the answer pipeline, in two steps so the caller can confirm in between
def prepare_answer(question, db=None):
    """Step 1: retrieve -> check score -> build prompt -> estimate cost. No model call.

    Returns a dict. If the top score is below the threshold, "answer" is already
    filled in and "messages" is None: there is nothing to send to the model.
    """
    if config.RELEVANCE_THRESHOLD is None:
        raise RuntimeError("Set RELEVANCE_THRESHOLD in src/config.py first.")

    if db is None:
        db = load_vector_store()
    results = retrieve(db, question)
    pages = pages_of(results)
    result = {"question": question, "pages": pages, "chunks": results,
              "messages": None, "estimate": None, "answer": None,
              "used_model": False, "usage": None, "cost": 0.0}

    # Weak match: answer without calling the model
    top_score = results[0][1] if results else 0.0
    if top_score < config.RELEVANCE_THRESHOLD:
        result["answer"] = ("I couldn't find this in the textbook. "
                            f"The closest pages were: pp. {', '.join(pages)}.")
        return result

    result["messages"] = build_messages(question, format_context(results))
    result["estimate"] = estimate_cost(result["messages"])
    return result

def make_model():
    """The chat model with the settings from config.py"""
    return ChatOpenAI(
        model=config.CHAT_MODEL,
        reasoning_effort=config.CHAT_REASONING_EFFORT,
        temperature=config.CHAT_TEMPERATURE,
        max_tokens=config.CHAT_MAX_TOKENS,
        stream_usage=True,  # also report token counts when streaming
    )

def save_response(result, response):
    """Put the model's answer, token usage and cost into the result"""
    result["used_model"] = True
    result["answer"] = response.content
    result["usage"] = response.usage_metadata
    if response.usage_metadata:
        result["cost"] = actual_cost(response.usage_metadata)

def call_model(result):
    """Step 2: send the prepared prompt to the model, wait for the whole answer"""
    response = make_model().invoke(result["messages"])
    save_response(result, response)
    return result

def stream_model(result):
    """Step 2, streaming: yields the answer piece by piece as it is generated.

    When the stream ends, the pieces are added together into one full response
    (text and token counts) and saved into result, like call_model does.
    """
    full = None
    for piece in make_model().stream(result["messages"]):
        full = piece if full is None else full + piece
        if piece.content:
            yield piece.content
    save_response(result, full)

# 5. showing the result
def print_answer(result):
    """Print the answer, the sources list and the cost"""
    print(f"\nQuestion: {result['question']}\n")
    print(result["answer"])
    if result["used_model"]:
        print(f"\nSources: pp. {', '.join(result['pages'])}")
        if result["usage"]:
            print(f"\n[{result['usage']['input_tokens']} input + {result['usage']['output_tokens']} "
                  f"output tokens, ${result['cost']:.5f}]")

def main():
    """Answer a question typed after the command"""
    question = " ".join(sys.argv[1:])
    if not question:
        sys.exit('Usage: python -m src.generation "your question"')

    result = prepare_answer(question)
    if result["messages"] is not None:  # good enough match: ask before spending
        if confirm_cost(result["estimate"]):
            call_model(result)
        else:
            result["answer"] = "Cancelled. The model was not called."
    print_answer(result)

if __name__ == "__main__":
    main()