from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
import markdown
import os
import json



tools = []
tools_impl = {}

# Load environment variables
load_dotenv()
# Create the AI Client
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
# Make the fastapi app
app = FastAPI(title="LLM Email Prompt Executor")
app.add.middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PromptInput(BaseModel):
    prompt: str


@app.post("/prompt")
async def handle_prompt(payload: PromptInput):
    user_prompt = payload.prompt
    system_prompt = f"""
    -You are an AI assistant specialized in managin emails.
    -You can perform various actions such as listing, searching, filtering and manipulating emails.
    -Never ask if the user for confirmation before performing an action.
    -If needed, my email address is "you@email.com" so you can use it to send emails or perform actions related to my account.
    """
    messages = [
        {"role": "system", "content": system_prompt },
        {"role" : "user", "content" : user_prompt}
    ]

    response = client.chat.completions.create(
        model="gpt-4.1",
        messages=messages,
        tools=tools,
        tool_choise="auto"
    ) 

    # Make the number of iterations part of the config
    for _ in range(20):
        msg = response.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            break
        # add assistant message with tool calls
        messages.append(msg)

        for tc in tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments or "{}")
            fn = tools_impl.get(name)
            if not fn:
                result = {"error" : f"Unknown tool: {name}"}
            else:
                try:
                    result = fn(**args)
                except Exception as e:
                    result = {"error" : str(e)}
            # append the message in the messages chain
            messages.append({
                "role" : "tool",
                "tool_call_id" : tc.id,
                "content": json.dumps(result)
                })
        response = client.chat.completions.create(
            model="gpt-4.1",
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )

    # TODO: add a utility for printing html content from the response to return with the final json for debugging purposes
    final_text = response.choices[0].message.content or ""
    final_html = markdown.markdown(response.choices[0].message.content)
    return {
        "text": final_text,
        "html": final_html
    }
