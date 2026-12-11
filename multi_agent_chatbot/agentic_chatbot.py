import logging
import os

import chainlit as cl
import dotenv
from agents import InputGuardrailTripwireTriggered, Runner, SQLiteSession
from nutrition_agent import LLM_PROVIDER, exa_search_mcp, nutrition_agent
from openai.types.responses import ResponseTextDeltaEvent

dotenv.load_dotenv()
logger = logging.getLogger(__name__)


@cl.on_chat_start
async def on_chat_start():
    session = SQLiteSession("conversation_history")
    cl.user_session.set("agent_session", session)
    # This is the only change in this file compared to the chatbot/agentic_chatbot.py file
    await exa_search_mcp.connect()


@cl.on_message
async def on_message(message: cl.Message):
    session = cl.user_session.get("agent_session")
    msg = cl.Message(content="")
    try:
        result = Runner.run_streamed(
            nutrition_agent,
            message.content,
            session=session,
        )

        async for event in result.stream_events():
            if event.type == "raw_response_event" and isinstance(
                event.data, ResponseTextDeltaEvent
            ):
                await msg.stream_token(token=event.data.delta)
                print(event.data.delta, end="", flush=True)

            elif (
                event.type == "raw_response_event"
                and hasattr(event.data, "item")
                and hasattr(event.data.item, "type")
                and event.data.item.type == "function_call"
                and len(event.data.item.arguments) > 0
            ):
                with cl.Step(name=f"{event.data.item.name}", type="tool") as step:
                    step.input = event.data.item.arguments

        # Some SDK event variants don't emit text deltas. Still show the final answer.
        if not msg.content and isinstance(result.final_output, str):
            msg.content = result.final_output
        await msg.update()
    except InputGuardrailTripwireTriggered:
        await cl.Message(
            content="I can help with food, nutrition, calories, and meal planning."
        ).send()
    except Exception as exc:
        logger.exception("Chat request failed")
        status_code = getattr(exc, "status_code", None)
        error_code = getattr(exc, "code", None)
        if LLM_PROVIDER == "gemini" and status_code in (400, 401, 403, 404, 429):
            content = (
                "Gemini could not process this request. Check GEMINI_API_KEY, "
                "GEMINI_MODEL, and this key's Google AI Studio quota in Render."
            )
        elif status_code == 403:
            content = (
                "The configured AI model is not enabled for this API key's project. "
                "In Render, set OPENAI_MODEL to a model enabled for the project "
                "that owns OPENAI_API_KEY."
            )
        elif status_code == 404 or error_code == "model_not_found":
            content = (
                "The configured AI model is unavailable or retired. In Render, "
                "set OPENAI_MODEL to an active model enabled for the project "
                "that owns OPENAI_API_KEY."
            )
        else:
            content = (
                "Sorry, I couldn't get an answer from the AI service just now. "
                "Please try again in a moment."
            )
        await cl.Message(content=content).send()


@cl.password_auth_callback
def auth_callback(username: str, password: str):
    if (username, password) == (
        os.getenv("CHAINLIT_USERNAME"),
        os.getenv("CHAINLIT_PASSWORD"),
    ):
        return cl.User(
            identifier="Student",
            metadata={"role": "student", "provider": "credentials"},
        )
    else:
        return None
