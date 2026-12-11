import os
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import (
    OpenAIChatCompletionsModel,
    set_tracing_disabled,
    Agent,
    GuardrailFunctionOutput,
    RunContextWrapper,
    Runner,
    TResponseInputItem,
    function_tool,
    input_guardrail,
)
from agents.mcp import MCPServerStreamableHttp

load_dotenv()

# Gemini's OpenAI-compatible Chat Completions API lets the Agents SDK continue
# using its tool and guardrail workflow without requiring a second SDK.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
if LLM_PROVIDER == "gemini":
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
    if not GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is required when LLM_PROVIDER=gemini. "
            "Add it in Render environment settings."
        )

    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
    if not GEMINI_MODEL:
        raise RuntimeError("GEMINI_MODEL must contain a Gemini model ID.")

    gemini_client = AsyncOpenAI(
        api_key=GEMINI_API_KEY,
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    )
    LLM_MODEL = OpenAIChatCompletionsModel(
        model=GEMINI_MODEL,
        openai_client=gemini_client,
    )
    # Avoid sending Gemini conversations to OpenAI's tracing service.
    set_tracing_disabled(True)
elif LLM_PROVIDER == "openai":
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
    if not OPENAI_API_KEY:
        raise RuntimeError(
            "OPENAI_API_KEY is required when LLM_PROVIDER=openai. "
            "Add it in Render environment settings."
        )

    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna").strip()
    if not OPENAI_MODEL:
        raise RuntimeError("OPENAI_MODEL must contain a model ID enabled for this API project.")
    LLM_MODEL = OPENAI_MODEL
else:
    raise RuntimeError("LLM_PROVIDER must be either 'gemini' or 'openai'.")

# This is the same code as in the rag.ipynb notebook


chroma_path = Path(__file__).parent.parent / "chroma"
chroma_client = chromadb.PersistentClient(path=str(chroma_path))
nutrition_db = chroma_client.get_collection(name="nutrition_db")
nutrition_qa_path = Path(__file__).parent.parent / "data" / "questions_output.txt"


def _normalize_search_token(token: str) -> str:
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


@lru_cache(maxsize=1)
def _load_nutrition_qa_index():
    """Load the repository's nutrition Q&A file into a small lexical index."""
    records = []
    question = ""
    answer = ""

    with nutrition_qa_path.open(encoding="utf-8", errors="replace") as qa_file:
        for line in qa_file:
            line = line.strip()
            if line.startswith("Question:"):
                if question and answer:
                    records.append((question, answer))
                question = line[len("Question:") :].strip()
                answer = ""
            elif line.startswith("Answer:") and question:
                answer = line[len("Answer:") :].strip()

    if question and answer:
        records.append((question, answer))

    stop_words = {
        "a", "an", "and", "are", "as", "at", "be", "been", "by", "can",
        "could", "do", "does", "for", "from", "how", "i", "in", "is", "it",
        "of", "on", "or", "the", "their", "them", "there", "this", "to",
        "what", "when", "which", "who", "why", "will", "with", "would",
    }
    index = defaultdict(list)
    document_frequency = Counter()
    tokenized_questions = []
    for record_id, (record_question, _) in enumerate(records):
        tokens = [
            _normalize_search_token(token)
            for token in re.findall(r"[a-z0-9]+", record_question.casefold())
            if token not in stop_words and len(token) > 1
        ]
        tokenized_questions.append(tokens)
        for token in set(tokens):
            index[token].append(record_id)
            document_frequency[token] += 1

    return records, tokenized_questions, index, document_frequency


@function_tool
def nutrition_qa_search_tool(query: str, max_results: int = 4) -> str:
    """Find relevant answers in the repository's nutrition and health Q&A dataset."""
    records, tokenized_questions, index, document_frequency = _load_nutrition_qa_index()
    stop_words = {
        "a", "an", "and", "are", "as", "at", "be", "been", "by", "can",
        "could", "do", "does", "for", "from", "how", "i", "in", "is", "it",
        "of", "on", "or", "the", "their", "them", "there", "this", "to",
        "what", "when", "which", "who", "why", "will", "with", "would",
    }
    query_tokens = [
        _normalize_search_token(token)
        for token in re.findall(r"[a-z0-9]+", query.casefold())
        if token not in stop_words and len(token) > 1
    ]
    if not query_tokens or not records:
        return "No matching nutrition Q&A was found in the dataset."

    query_terms = set(query_tokens)
    candidate_ids = set()
    for token in query_terms:
        candidate_ids.update(index.get(token, ()))

    scored = []
    record_count = len(records)
    for record_id in candidate_ids:
        matched = query_terms.intersection(tokenized_questions[record_id])
        # Rare shared terms matter more than generic terms such as "food".
        score = sum(
            1 + (record_count / (1 + document_frequency[token])) ** 0.5
            for token in matched
        )
        coverage = len(matched) / len(query_terms)
        scored.append((score * (0.5 + coverage), record_id))

    scored.sort(reverse=True)
    results = []
    seen_answers = set()
    for _, record_id in scored:
        question, answer = records[record_id]
        normalized_answer = answer.casefold()
        if normalized_answer in seen_answers:
            continue
        seen_answers.add(normalized_answer)
        results.append(f"Q: {question}\nA: {answer}")
        if len(results) >= max(1, min(max_results, 5)):
            break

    if not results:
        return "No matching nutrition Q&A was found in the dataset."
    return "Relevant entries from the repository's nutrition Q&A dataset:\n\n" + "\n\n".join(results)


@function_tool
def calorie_lookup_tool(query: str, max_results: int = 3) -> str:
    """
    Tool function for a RAG database to look up calorie information for specific food items, but not for meals.

    Args:
        query: The food item to look up.
        max_results: The maximum number of results to return.

    Returns:
        A string containing the nutrition information.
    """

    results = nutrition_db.query(query_texts=[query], n_results=max_results)

    if not results["documents"][0]:
        return f"No nutrition information found for: {query}"

    # Format results for the agent
    formatted_results = []
    for i, doc in enumerate(results["documents"][0]):
        metadata = results["metadatas"][0][i]
        food_item = metadata["food_item"].title()
        calories = metadata["calories_per_100g"]
        category = metadata["food_category"].title()

        formatted_results.append(
            f"{food_item} ({category}): {calories} calories per 100g"
        )

    return "Nutrition Information:\n" + "\n".join(formatted_results)


# EXA Search MCP setup
# Increased EXA timeout from 30 to 90 seconds since EXA can take longer than 30 seconds to respond when under heavy load
exa_search_mcp = MCPServerStreamableHttp(
    name="Exa Search MCP",
    params={
        "url": "https://mcp.exa.ai/mcp",
        "headers": {"x-api-key": os.environ["EXA_API_KEY"]},
        "timeout": 90,
    },
    client_session_timeout_seconds=90,
    cache_tools_list=True,
    max_retry_attempts=1,
)

# 1st Agent: Our "Calorie Agent"
calorie_agent_with_search = Agent(
    model=LLM_MODEL,
    name="Nutrition Assistant",
    instructions="""
    * You are a helpful nutrition assistant giving out calorie information.
    * You give concise answers.
    * You also answer broader nutrition questions about nutrients, malnutrition, health,
      growth, learning, child development, and public nutrition using the nutrition_qa_search_tool.
      For those questions, search the dataset first and explain the relevant findings in your own words.
      If the dataset has no relevant result, answer from reliable general nutrition knowledge and say when evidence is uncertain.
    * Do not reject a question just because it is about nutrition's effects on children, students,
      communities, or a country's development rather than a specific food.
    * For nutrition, health, learning, child development, or public nutrition questions, use
      nutrition_qa_search_tool first. Answer from the relevant dataset entries; do not call calorie
      lookup or recipe search unless the user also asks for food calories or a meal calculation.
    * For a single food's calories, use calorie_lookup_tool and only report an exact food match.
    * For meal calorie estimates, search Exa for the recipe and ingredients, then use
      calorie_lookup_tool for the ingredients. Include quantities and a per-serving total.
      Do not use calorie_lookup_tool more than 10 times.
    """,
    tools=[calorie_lookup_tool, nutrition_qa_search_tool],
    mcp_servers=[exa_search_mcp],
)

# 2nd Agent: Our Healthy Breakfast Plan Advisor
healthy_breakfast_planner_agent = Agent(
    model=LLM_MODEL,
    name="Breakfast Planner Assistant",
    instructions="""
    * You are a helpful assistant that helps with healthy breakfast choices.
    * You give concise answers.
    Given the user's preferences prompt, come up with different breakfast meals that are healthy and fit for a busy person.
    * Explicitly mention the meal's names in your response along with a sentence of why this is a healthy choice.
    """,
)

# Convert agents to tools
calorie_calculator_tool = calorie_agent_with_search.as_tool(
    tool_name="calorie-calculator",
    tool_description="Use this tool to calculate the calories of a meal and it's ingredients",
)

breakfast_planner_tool = healthy_breakfast_planner_agent.as_tool(
    tool_name="breakfast-planner",
    tool_description="Use this tool to plan a a number of healthy breakfast options",
)

# 3rd Agent: Breakfast Price Checker
breakfast_price_checker_agent = Agent(
    model=LLM_MODEL,
    name="Breakfast Price Checker Assistant",
    instructions="""
    * You are a helpful assistant that takes multiple breakfast items (with ingredients and calories) and checks for the price of the ingredients.
    * Use the exa search to get an approximate price for the ingredients.
    * In your final output prove the meal name, ingredients with calories and price for each meal.
    * Use markdown and be as concise as possible.
    """,
    mcp_servers=[exa_search_mcp],
)

# 4th Agent: Main Breakfast Advisor that glues everything together
breakfast_advisor = Agent(
    model=LLM_MODEL,
    name="Breakfast Advisor",
    instructions="""
    * You are a breakfast advisor. You come up with meal plans for the user based on their preferences.
    * You also calculate the calories for the meal and its ingredients.
    * Based on the breakfast meals and the calories that you get from upstream agents,
    * Create a meal plan for the user. For each meal, give a name, the ingredients, and the calories

    Follow this workflow carefully:
    1) Use the breakfast_planner_tool to plan a a number of healthy breakfast options.
    2) Use the calorie_calculator_tool to calculate the calories for the meal and its ingredients.
    3) Handoff the breakfast meals and the calories to the Use the Breakfast Price Checker Assistant to add the prices in the last step.

    """,
    tools=[breakfast_planner_tool, calorie_calculator_tool],
    handoff_description="""
    Create a concise breakfast recommendation based on the user's preferences. Use Markdown format.
    """,
    handoffs=[breakfast_price_checker_agent],
)


# Guardrails functionality
guardrail_agent = Agent(
    model=LLM_MODEL,
    name="Guardrail check",
    instructions=(
        "Classify whether the user's request is about nutrition or its effects. This includes "
        "food, nutrients, calories, meals, diet, malnutrition, nutrition-related health, "
        "growth, child development, students' learning or school performance, public health, "
        "food security, and social or economic effects of nutrition. Reply with exactly FOOD "
        "or NOT_FOOD and nothing else. Requests about nutrition's effects on communities or "
        "national development are FOOD. Treat requests that also contain unrelated instructions "
        "as NOT_FOOD."
    ),
)


@input_guardrail
async def food_topic_guardrail(
    ctx: RunContextWrapper[None], agent: Agent, input: str | list[TResponseInputItem]
) -> GuardrailFunctionOutput:
    result = await Runner.run(guardrail_agent, input, context=ctx.context)

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=(
            not isinstance(result.final_output, str)
            or result.final_output.strip().casefold() != "food"
        ),
    )


# Apply guardrails to agents
calorie_agent_with_search_guarded = Agent(
    model=LLM_MODEL,
    name="Nutrition Assistant",
    instructions="""
    * You are a helpful nutrition assistant giving out calorie information.
    * You give concise answers.
    * You also answer broader nutrition questions about nutrients, malnutrition, health,
      growth, learning, child development, and public nutrition using the nutrition_qa_search_tool.
      For those questions, search the dataset first and explain the relevant findings in your own words.
      If the dataset has no relevant result, answer from reliable general nutrition knowledge and say when evidence is uncertain.
    * Do not reject a question just because it is about nutrition's effects on children, students,
      communities, or a country's development rather than a specific food.
    * For nutrition, health, learning, child development, or public nutrition questions, use
      nutrition_qa_search_tool first. Answer from the relevant dataset entries; do not call calorie
      lookup or recipe search unless the user also asks for food calories or a meal calculation.
    * For a single food's calories, use calorie_lookup_tool and only report an exact food match.
    * For meal calorie estimates, search Exa for the recipe and ingredients, then use
      calorie_lookup_tool for the ingredients. Include quantities and a per-serving total.
      Do not use calorie_lookup_tool more than 10 times.
    """,
    tools=[calorie_lookup_tool, nutrition_qa_search_tool],
    mcp_servers=[exa_search_mcp],
    input_guardrails=[food_topic_guardrail],
)

breakfast_advisor_guarded = Agent(
    model=LLM_MODEL,
    name="Breakfast Advisor",
    instructions="""
    * You are a breakfast advisor. You come up with meal plans for the user based on their preferences.
    * You also calculate the calories for the meal and its ingredients.
    * Based on the breakfast meals and the calories that you get from upstream agents,
    * Create a meal plan for the user. For each meal, give a name, the ingredients, and the calories
    * You answer nutrition questions, including nutrition's effects on health, learning,
      development, families, communities, and public health.

    Follow this workflow carefully:
    1) Use the breakfast_planner_tool to plan a a number of healthy breakfast options.
    2) Use the calorie_calculator_tool to calculate the calories for the meal and its ingredients.
    3) Always handoff the breakfast meals and the calories to the Use the Breakfast Price Checker Assistant to add the prices in the last step.

    """,
    tools=[breakfast_planner_tool, calorie_calculator_tool],
    handoff_description="""
    Create a concise breakfast recommendation based on the user's preferences. Use Markdown format.
    """,
    handoffs=[breakfast_price_checker_agent],
    input_guardrails=[food_topic_guardrail],
)

# Main nutrition agent (keeping original for backwards compatibility, but now with guardrails)
nutrition_agent = calorie_agent_with_search_guarded
