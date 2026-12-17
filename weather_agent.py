# Please install OpenAI SDK first: `pip3 install openai`
import os
import json
import subprocess
from dotenv import load_dotenv
from openai import OpenAI
from langsmith import traceable
from langsmith.wrappers import wrap_openai

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")

@traceable
def get_weather(city:str):
    print("tool called")
    return "31 Deg Cel"

@traceable
def run_command(command):
    print(command)
    result = subprocess.run(command,shell=True)
    print(result)
    return str(result)

available_tools = {
    "get_weather":{
        "fn":get_weather,
        "description":"Takes a city name as input and return weather detail"
    },
    "run_command":{
        "fn":run_command,
        "description":"Takes a command as input and execute on system and return the result"
    }
}

client = wrap_openai(OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key=API_KEY,
))

system_prompt = f"""
    You are an helpful AI assistant who is specialized in resolving user query.
    Your work on start, plan, action, observe mode.
    For the given user query and available tools, plan the step by step execution, based on planning, 
    select the relevant tool from the available tools, and based on the tool selection you perform an action to call the tool.
    Wait for the observation and based on the observation from the tool call resolve the user query.

    Rules:
    - Follow the Output JSON format.
    - Always perform one step at a time and wait for next input
    - Carefully analyse the user query

    Output JSON Format:
    {{
        "step":"string",
        "content":"string",
        "function":"The name of function if the step is action"
        "input":"The input parameter for function",
    }}

    Available Tools:
    - get_weather: Takes a city name as input and return weather detail
    - run_command: Takes a command as input and execute on system and return the result

    Example:
    User Query: What is the weather of new york?
    Output: {{ "step":"plan","content":"The user is interested in weather data of new york" }}
    Output: {{ "step":"plan","content":"From the available tools I should call get_weather" }}
    Output: {{ "step":"action","function":"get_weather","input":"new york" }}
    Output: {{ "step":"observe","output":"12 Degree Cel" }}
    Output: {{ "step":"output","content":"The weather for new york seems 12 De Celsius" }}
"""

messages = [
    {"role":"system","content":system_prompt}
]


while True:

    user_query = input('> ')

    messages.append({"role":"user","content":user_query})

    while True:
        
        response = client.chat.completions.create(
    
            model="meta/muse-ember-1.1:free",
            response_format={"type":"json_object"},
            messages=messages
            # stream=True,

        )

        parsed_output = json.loads(response.choices[0].message.content)
        messages.append({"role":"assistant","content":json.dumps(parsed_output)})

        if parsed_output.get("step") == "plan":
            print(f"Thought: {parsed_output.get('content')}")
            continue

        if parsed_output.get("step") == "action":
            tool_name = parsed_output.get("function")
            tool_input = parsed_output.get("input")

            if available_tools.get(tool_name, False) != False:
                output = available_tools[tool_name].get("fn")(tool_input)
                messages.append({"role":"assistant","content":json.dumps({"step":"observe","output":output})})
                continue
            
        if parsed_output.get("step") == "output":
            print(f"Output: {parsed_output.get('content')}")
            break

    # print(response.choices[0].message.content)