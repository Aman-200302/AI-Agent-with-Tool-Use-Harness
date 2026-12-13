# instead of hardcoding functions/tools use other written using our own harness. -> MCP, and handle / commands.

import os
import sys

from dotenv import load_dotenv

sys.stdout.reconfigure(encoding="utf-8")


import asyncio
import json
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import APIConnectionError, APIError, APITimeoutError,OpenAIError, AsyncOpenAI
from pydantic import BaseModel

ROOT = Path(__file__).parent
WORKSPACE = ROOT / "workspace"
WORKSPACE.mkdir(exist_ok=True)
MEMORY_FILE = ROOT / "memory.md"
MCP_CONFIG = ROOT / "mcp_servers.json"


load_dotenv()

# Models config
class ModelConfig(BaseModel):
    base_url : str
    api_key : str = "none"
    model : str

MODELS : dict[str, ModelConfig] = {
    "local" : ModelConfig(
        base_url = "http://localhost:11434/v1",
        api_key = "ollama",
        model = "sorc/qwen3.5:0.8b"
    ),
    "local-small" : ModelConfig(
        base_url = "http://localhost:11434/v1",
        api_key = "ollama",
        model = "qwen2.5:0.5b"
    ),
    "gpt" : ModelConfig(
        base_url = "https://api.openai.com/v1",
        api_key = os.getenv("OPENAI_API_KEY" , ""),
        model = "gpt-5.2"
    ),
    "claude" : ModelConfig(
        base_url = "https://api.anthropic.com/v1",
        api_key = os.getenv("CLAUDE_API_KEY", ""),
        model = "claude-sonnet-5"
    )
}

model = "local"         # switch at runtime with /model


########################################### memory : a md file that's it. ########################################

def load_memory() -> str:
    if MEMORY_FILE.is_file():
        return MEMORY_FILE.read_text(encoding="utf-8")
    return "(nothing saved yet)"

def save_memory(fact:str)->str:
    """Append one fact about the user to long-term memory."""
    with MEMORY_FILE.open("a", encoding="utf-8") as f:
        f.write(f"- {fact}\n")
    return f"saved: {fact}"




################################ Our own local Tools ###################################

def list_files() -> str:
    """List down files in the assistant's workspace folder."""
    return "\n".join([p.name for p in WORKSPACE.iterdir()]) or ""

def read_file(file_name:str) -> str:
    """Read a file from the workspace folder."""
    PATH = WORKSPACE / file_name
    if not PATH.is_file():
        return f"Error: no file named {file_name}"
    return PATH.read_text(encoding="utf-8")


LOCAL_TOOLS = {"list_files" : list_files, "read_file" : read_file, "save_memory": save_memory}


TOOL_SCHEMAS = [
    {
        "type":"function",
        "function" : {
            "name" : "list_files",
            "description" : "List down files in the assistant's workspace folder.",
            "parameters" : {"type":"object", "properties":{}},
        },
    },
    {
        "type":"function",
        "function" : {
            "name" : "read_file",
            "description" : "Read a file from the workspace folder.",
            "parameters" : {
                "type" : "object",
                "properties" : {"file_name":{"type":"string"}},
                "required" : ["file_name"],                 
            },
        },
    },
    {
        "type":"function",
        "function" : {
            "name" : "save_memory",
            "description" : (
                "Save one short fact about the user to long-term memory."
                "Use whenever you learn something worth remembering: their"
                "name, preferences, projects, recurring tasks."
            ),
            "parameters" : {
                "type" : "object",
                "properties" : {"fact":{"type":"string"}},
                "required" : ["fact"],                 
            },
        },
    },
    
]


####################################### MCP Component ################################

# Each server is just a command to launch. same format claude code uses.
raw_config = json.loads(MCP_CONFIG.read_text(encoding="utf-8"))
MCP_SERVERS = raw_config.get("mcpServers", raw_config)

mcp_sessions : dict[str, ClientSession] = {}

async def connect_mcp(stack:AsyncExitStack):
    """Launch each mcp server and merge it's tools into TOOL_SCHEMAS"""
    for name, parameters in MCP_SERVERS.items():
        server_params = StdioServerParameters(**parameters)
        read, write = await stack.enter_async_context(stdio_client(server_params))
        session = await stack.enter_async_context(ClientSession(read,write))
        await session.initialize()

        tools = (await session.list_tools()).tools

        for tool in tools:
            mcp_sessions[tool.name] = session
            TOOL_SCHEMAS.append(
                {
                    "type" : "function",
                    "function" : {
                        "name": tool.name,
                        "description" : tool.description ,
                        "parameters" : tool.input_schema
                    },
                }
            )
        print(f" [mcp] connected {name}: {[t.name for t in tools]}.")   

async def run_tool(name:str, params:dict) -> str:
    """Run a tool - ours directory or an MCP server's over the protocol."""

    if name in LOCAL_TOOLS:

        try:
            return LOCAL_TOOLS[name](**params)
        except Exception as e:
            return f"Tool error: {e}"

    result = await mcp_sessions[name].call_tool(name, arguments=params)
    return "\n".join(c.text for c in result.content if hasattr(c, "text"))


################################## agent loop (same as v2) #################################


SYSTEM_PROMPT = """
you are a helpful professional assistant running inside a custom harness. Be concise.

The user's workspace folder holds their personal files : Notes, Todo list, ideas etc.
You have tools to list, read and over-write or append based  on task, in those files.


Here is what you remember about the user from the previous sessions :
{memory}

When you learn a new lasting fact about user save it with save_memory."""


messages = [{"role": "system", "content" : SYSTEM_PROMPT.format(memory=load_memory())}]



################################  Run Agent #################################################


async def run_agent(q:str, messages : list) -> str | None:
        
    while True:
        try:
            cfgs = MODELS[model]

            client = AsyncOpenAI(base_url=cfgs.base_url, api_key=cfgs.api_key)

            while True:
                response = await client.chat.completions.create(
                    model=cfgs.model,
                    messages = messages,
                    tools=TOOL_SCHEMAS,
                    extra_body = {"think":True}
                )

                message = response.choices[0].message

                if not message.tool_calls:
                    return message.content or ""
                
                messages.append(message)

                # if it is a tool call give it result ONCE

                for call in message.tool_calls:
                    args = json.loads(call.function.arguments or "{}")
                    print(f" [tool] {call.function.name} ({args})")
                    result = await run_tool(call.function.name, (args))
                    messages.append({"role": "tool","tool_call_id": call.id, "content" : result}) 

        except APIConnectionError:
            print("\nCannot reach Ollama. Make sure it is running.")
            return None
        except APITimeoutError:
            print("\nModel took too long to respond.")
            return None
        except APIError as e:
            print(f"\nIssue from model side: {e}")
            return None


####################################### Handle / commands #########################################

def handle_commands(line:str) -> bool:
    """Return True if line is a command."""
    global model

    if not line.startswith("/"):
        return False
    
    cmd, _,args = line.partition(" ")

    if cmd == "/models":
        for name, cfg in MODELS.items():
            marker = "*" if name == model else " "
            print(f" {marker} {name:<12} {cfg.model} {cfg.base_url}")
    elif cmd == "/model":
        if args in MODELS:
            model = args
            print(f" switched to {args} ({MODELS[args].model}.)")
        else:
            print(f" Unknown Model {args} - try /models")
    elif cmd == "/tools":
        for schema in TOOL_SCHEMAS:
            fn = schema["function"]
            origin = "Local" if fn["name"] in LOCAL_TOOLS else "mcp"
            print(f" [{origin}] {fn["name"]} : {fn["description"][:60]}")
    elif cmd == "/memory":
        print(load_memory())
    elif cmd == "quit":
        raise SystemExit
    else:
        print(" commands : /models, /model <name>, /tools, /memory, /quit")
    return True




async def main():
    async with AsyncExitStack() as stack :
        print(" starting harness... ")
        await connect_mcp(stack)
        print(f" v3 assistent ({model}) with {len(TOOL_SCHEMAS)} tools - crtl+c to quit.")
        print(" commands : /models, /model <name>, /tools, /memory, /quit")
        try:
            while True:
                question = (await asyncio.to_thread(input, "\n😁You: ")).strip()
                if not question or handle_commands(question):
                    continue
                if question.lower() in ["exit", "quit", "bye"]:
                    print("Bye!")
                    break
                
                
                messages =[{"role":"system", "content": SYSTEM_PROMPT.format(memory=load_memory())},
                {"role":"user", "content":question}
                ]
                try:
                    print("\n 🤖assistant: ", await run_agent(question, messages=messages))
                except OpenAIError as e:
                    print(f"\n[API Error]: {e}")

        except (EOFError, KeyboardInterrupt):
            print("\nBye!")

if __name__ == "__main__":
    asyncio.run(main())