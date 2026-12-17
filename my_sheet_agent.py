import os
import json
from dotenv import load_dotenv
from openai import OpenAI
from langsmith import traceable
from langsmith.wrappers import wrap_openai
import gspread
from google.oauth2.service_account import Credentials

load_dotenv()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
SHEET_ID = os.getenv("GOOGLE_SHEET_ID")
SERVICE_ACCOUNT_FILE = os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE", "service_account.json")
OAUTH_CREDENTIALS_FILE = os.getenv("GOOGLE_OAUTH_CREDENTIALS_FILE", "credentials.json")
AUTHORIZED_USER_FILE = os.getenv("GOOGLE_AUTHORIZED_USER_FILE", "authorized_user.json")

SCOPES = [
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
]


def get_spreadsheet():
    gc = gspread.oauth(
        credentials_filename=OAUTH_CREDENTIALS_FILE,
        authorized_user_filename=AUTHORIZED_USER_FILE,
        scopes=SCOPES,
    )
    sheet_id = os.getenv("GOOGLE_SHEET_ID")
    spreadsheet = gc.open_by_key(sheet_id)

    print("Spreadsheet title:", spreadsheet.title)
    print("Available tabs:", [ws.title for ws in spreadsheet.worksheets()])
    return gc.open_by_key(SHEET_ID)


def _normalize_input(raw_input, expected_keys=None):
    """Accepts either a dict or a JSON string from the model's 'input' field."""
    if isinstance(raw_input, str):
        raw_input = json.loads(raw_input)
    if not isinstance(raw_input, dict):
        raise ValueError("Tool input must be a JSON object.")
    return raw_input


@traceable
def read_sheet(raw_input):
    """Reads all records from a worksheet tab. Input: {"tab": "Orders"}"""
    data = _normalize_input(raw_input)
    tab_name = data.get("tab", "Sheet1")
    ws = get_spreadsheet().worksheet(tab_name)
    records = ws.get_all_records()
    return json.dumps({"tab": tab_name, "row_count": len(records), "rows": records})


@traceable
def append_row(raw_input):
    """Appends one row to a worksheet tab. Input: {"tab": "Expenses", "row": ["2026-12-15", "Packaging", 450, "Paid"]}"""
    data = _normalize_input(raw_input)
    tab_name = data.get("tab", "Sheet1")
    row = data.get("row", [])
    if not isinstance(row, list) or not row:
        return json.dumps({"error": "Provide a non-empty 'row' list."})
    ws = get_spreadsheet().worksheet(tab_name)
    res = ws.append_row(row, value_input_option="USER_ENTERED")
    return json.dumps({"status": "appended", "updated_range": res.get("updates", {}).get("updatedRange")})


@traceable
def update_cell(raw_input):
    """Updates a single cell in A1 notation. Input: {"tab": "Orders", "cell": "E4", "value": "Shipped"}"""
    data = _normalize_input(raw_input)
    tab_name = data.get("tab", "Sheet1")
    cell = data.get("cell")
    value = data.get("value")
    if not cell:
        return json.dumps({"error": "Provide 'cell' in A1 notation (e.g., 'E4')."})
    ws = get_spreadsheet().worksheet(tab_name)
    ws.update_acell(cell, value)
    return json.dumps({"status": "updated", "tab": tab_name, "cell": cell, "value": value})


@traceable
def find_rows(raw_input):
    """Finds rows matching a column value (case-insensitive). Input: {"tab": "Inventory", "column": "Status", "value": "Low Stock"}"""
    data = _normalize_input(raw_input)
    tab_name = data.get("tab", "Sheet1")
    column = data.get("column")
    value = str(data.get("value", "")).strip().lower()
    ws = get_spreadsheet().worksheet(tab_name)
    records = ws.get_all_records()
    matches = []
    # Sheet row index starts at 2 because row 1 is headers
    for idx, row in enumerate(records, start=2):
        if str(row.get(column, "")).strip().lower() == value:
            matches.append({"row_number": idx, "data": row})
    return json.dumps({"tab": tab_name, "matches": matches})


available_tools = {
    "read_sheet": {
        "fn": read_sheet,
        "description": 'Reads rows as objects from a tab. Input JSON: {"tab": "TabName"}',
    },
    "append_row": {
        "fn": append_row,
        "description": 'Appends a new row to a tab. Input JSON: {"tab": "TabName", "row": [val1, val2, ...]}',
    },
    "update_cell": {
        "fn": update_cell,
        "description": 'Updates one cell by A1 address. Input JSON: {"tab": "TabName", "cell": "D5", "value": "Paid"}',
    },
    "find_rows": {
        "fn": find_rows,
        "description": 'Finds matching rows with their sheet row_number. Input JSON: {"tab": "TabName", "column": "ColName", "value": "match"}',
    },
}

client = wrap_openai(
    OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
    )
)

system_prompt = """
You are a small-business operations assistant working with a Google Sheet.
You operate in a start -> plan -> action -> observe -> output loop.

Rules:
- Always reply with ONE valid JSON object per turn.
- Perform one step at a time and wait for the next message.
- Whenever an action is asked to perform, first analyze it if can be done with excel formulas. If it can be done with excel formulas, always go by that method, instead of getting all the sheet data into your context.
- If the excel formula for the action can be optimized, use optimized formula
- When calling a tool, set "step": "action", "function": "<tool_name>", and "input": <JSON object or string>.
- Use "find_rows" or "read_sheet" before updating a specific cell so you know the exact row number and column letter.
- Never invent sheet data; base answers on tool observations.

Output JSON Format:
{
  "step": "plan" | "action" | "output",
  "content": "Explanation or final answer to the user",
  "function": "Name of tool when step is action",
  "input": {}
}

Available Tools:
- read_sheet: Reads rows from a tab. Input: {"tab": "Orders"}
- append_row: Appends a row to a tab. Input: {"tab": "Expenses", "row": ["2026-12-15", "Supplies", 1200, "Pending"]}
- update_cell: Updates one cell in A1 notation. Input: {"tab": "Orders", "cell": "E3", "value": "Paid"}
- find_rows: Finds matching rows and returns row_number. Input: {"tab": "Invoices", "column": "Status", "value": "Unpaid"}

Example:
User Query: Mark order ORD-102 as Shipped in the Orders tab.
Turn 1: {"step": "plan", "content": "Search the Orders tab for ORD-102 to find its row number."}
Turn 2: {"step": "action", "function": "find_rows", "input": {"tab": "Orders", "column": "Order ID", "value": "ORD-102"}}
(After observe)
Turn 3: {"step": "plan", "content": "Row 4 matches ORD-102. I will read the tab or update the Status column once confirmed."}
Turn 4: {"step": "action", "function": "update_cell", "input": {"tab": "Orders", "cell": "E4", "value": "Shipped"}}
(After observe)
Turn 5: {"step": "output", "content": "Order ORD-102 (row 4) has been updated to Shipped."}
"""

messages = [{"role": "system", "content": system_prompt}]
MAX_STEPS = 10

while True:
    user_query = input("> ").strip()
    if not user_query:
        continue
    if user_query.lower() in {"exit", "quit"}:
        break

    messages.append({"role": "user", "content": user_query})
    steps = 0

    while steps < MAX_STEPS:
        steps += 1
        response = client.chat.completions.create(
            model="meta/muse-ember-1.1:free",
            response_format={"type": "json_object"},
            messages=messages,
        )

        raw_content = response.choices[0].message.content
        try:
            parsed_output = json.loads(raw_content)
        except json.JSONDecodeError:
            messages.append({"role": "assistant", "content": raw_content})
            messages.append(
                {
                    "role": "user",
                    "content": 'Invalid JSON. Respond strictly with one valid JSON object matching the schema.',
                }
            )
            continue

        messages.append({"role": "assistant", "content": json.dumps(parsed_output)})
        step = parsed_output.get("step")

        if step == "plan":
            print(f"Thought: {parsed_output.get('content')}")
            continue

        if step == "action":
            tool_name = parsed_output.get("function")
            tool_input = parsed_output.get("input", {})

            tool_entry = available_tools.get(tool_name)
            if not tool_entry:
                obs = json.dumps({"error": f"Unknown tool '{tool_name}'"})
            else:
                try:
                    obs = tool_entry["fn"](tool_input)
                except Exception as exc:
                    obs = json.dumps({"error": str(exc)})

            print(f"Action [{tool_name}]: {obs}")
            messages.append({"role": "user", "content": f"Observation: {obs}"})
            continue

        if step == "output":
            print(f"Output: {parsed_output.get('content')}")
            break
    else:
        print("Output: Reached maximum step limit before completing the task.")