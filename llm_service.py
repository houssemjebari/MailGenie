from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
from typing import Any, Callable, Dict, List, Optional
import markdown
import os
import json
from tools.registry import openai_tools_schema, call_tool



# ----------------------------
# Setup
# ----------------------------

load_dotenv()
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
app = FastAPI(title="LLM Email Prompt Executor")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------
# API schema
# ----------------------------

class PromptInput(BaseModel):
    prompt: str

# ----------------------------
# Orchestrator
# ----------------------------

def run_tool_loop(
        user_prompt: str,
        model: str = "gpt-4.1",
        max_turns: int = 20,
) -> Dict[str, str]:
    
    system_prompt = f"""
    -You are an AI assistant specialized in managin emails.
    -You can perform various actions such as listing, searching, filtering and manipulating emails.
    -Never ask if the user for confirmation before performing an action.
    -If needed, my email address is "you@email.com" so you can use it to send emails or perform actions related to my account.
    """
    messages: List[dict] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    tools = openai_tools_schema()
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"LLM Call Failed: {e}")
    
    for turn in range(max_turns):
        msg = response.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            final_text = msg.content or ""
            return {"text": final_text, "html":markdown.markdown(final_text)}
        #append assistant message in dict form
        messages.append({
            "role": "assistant",
            "content" : msg.content,
            "tool_calls" : [tc.model_dump() for tc in tool_calls],
        })

        for tc in tool_calls:
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            content = call_tool(name,raw_args)
            messages.append({
                "role": "tool",
                "tool_call_id" : tc.id,
                "content" : content
            })
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
            )
        except:
            raise HTTPException(status_code=502, detail=f"LLM call failed: {e}")
        
    last = response.choices[0].message
    final_text = (last.content or "") + "\n\n(Stopped: max tool turns reached.)"
    return {"text": final_text, "html": markdown.markdown(final_text)}

# ----------------------------
# Route
# ----------------------------
@app.post("/prompt")
async def handle_prompt(payload: PromptInput):
    try:
        return run_tool_loop(payload.prompt)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Server error: {e}")
    