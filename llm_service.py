from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
from typing import Any, Callable, Dict, List, Optional
import markdown
import os
import json


# ----------------------------
# Tools (schemas + implementations)
# ----------------------------
tools: List[dict] = []
tools_impl: Dict[str, Callable[..., Any]] = {}

def tool_result_ok(result: Any) -> str:
    return json.dumps({"ok": True, "result": result})

def tool_result_err(err_type: str, message: str, extra: Optional[dict]=None) -> str:
    payload = {"ok": False, "error": { "type": err_type, "message": message}}
    if extra: 
        payload["error"]["extra"] = extra
    return json.dumps(payload)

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
            # parse args
            try:
                args = json.loads(raw_args)
                if not isinstance(args, dict):
                    raise ValueError("Tool arguments must be a JSON object")

            except Exception as e:
                messages.append({
                    "role" : "tool",
                    "tool_call_id" : tc.id,
                    "content" : tool_result_err(
                        "BadArguments",
                        f"Failed to parse JSON args: {e}",
                        extra={"raw_args" : raw_args}
                    )
                })
                continue
            # find the tool implementation
            fn = tools_impl.get(name)
            if not fn:
                messages.append({
                    "role" : "tool",
                    "tool_call_id" : tc.id,
                    "content" : tool_result_err(
                        "UnknownTool",
                        f"Tool '{name}' is not registered",
                        extra={"available_tools", sorted(tools_impl.keys())}
                    )
                })
                continue
            try:
                result = fn(**args)
                content = tool_result_ok(result)
            except Exception as e:
                content = tool_result_err("ToolExcecutionError", str(e))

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
    