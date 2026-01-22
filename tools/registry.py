from __future__ import annotations
import json 
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Type
from pydantic import BaseModel, ValidationError


@dataclass
class ToolSpec:
    name: str
    description: str
    args_model: Optional[Type[BaseModel]]
    fn: Callable[..., Any]

TOOLS: Dict[str, ToolSpec] = {}

def ok(result: Any) -> str:
    """Standard success envelope returned to the model."""
    return json.dumps({"ok":True, "result":result})

def err(err_type:str, message: str, extra: Optional[dict] = None) -> str:
    """Standard error envelope returned to the model."""
    payload = {"ok": False, "error": {"type": err_type, "message": message}}
    if extra:
        payload["error"]["extra"] = extra
    return json.dumps(payload)

def tool(
        *,
        name: Optional[str] = None,
        description: str = "",
        args_model: Optional[Type[BaseModel]] = None
):
    """
    Decorator to register a function as a tool.

    - args_model: optional Pydantic model for strict arg validation.
    - Also enables auto-generation of OpenAI tool schema.
    """
    def decorator(fn: Callable[..., Any]) -> Callable[...,  Any]:
        tool_name = name or fn.__name__
        if tool_name in TOOLS:
            raise AttributeError("Function name exists already")
        TOOLS[tool_name] = ToolSpec(
            name=tool_name,
            description=description or (fn.__doc__ or "").strip(),
            args_model=args_model,
            fn=fn
        )
        return fn
    return decorator

def openai_tools_schema() -> List[dict]:
    """
    Build the `tools=[...]` schema for OpenAI from registered tools.
    Uses args_model JSON schema when available.
    """
    out: List[dict] = []
    for spec in TOOLS.values():
        if spec.args_model is None:
            params_schema = {
                "type" : "object",
                "properties" : {},
                "additionalProperties": True
            }
        else:
            params_schema = spec.args_model.model_json_schema()

    out.append({
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": params_schema,
                }
            })
    return out


def call_tool(name: str, raw_args:str) -> str:
    """
    Execute a tool by name with JSON args string.
    Always returns a JSON-string envelope to feed back to the model.
    """
    spec = TOOLS.get(name)
    # Tool validation
    if not spec:
        return err("UnknownTool", f"Tool '{name}' is not registered.", extra={
            "available_tools" : sorted(TOOLS.keys())
        })
    # JSON arguments validation
    try:
        args = json.loads(raw_args or "{}")
        if not isinstance(args, dict):
            return err("BadArguments", "Tool arguments must be a JSON object.")
    except Exception as e:
        return err("BadArguments", f"Failed to parse JSON args: {e}", extra={"raw_args": raw_args})
    # Pydantic arguments validation
    if spec.args_model is not None:
        try:
            args = spec.args_model(**args).model_dump()
        except ValidationError as e:
            return err("BadArguments", "Argument Validation Failed.", extra={"details": e.errors()})
    # Execute
    try:
        result = spec.fn(**args)
        return ok(result)
    except Exception as e:
        return err("ToolExecutionError", str(e))
    
    
