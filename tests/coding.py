import ast
import json
import secrets
import sqlite3
import statistics
import tempfile
import time
from pathlib import Path


def tool(tool_name, description, **fields):
    schema = dict(type="object", properties={k: dict(type=v) for k, v in fields.items()},
                  required=list(fields), additionalProperties=False)
    return dict(type="function", function=dict(name=tool_name, description=description, parameters=schema))


READ = tool("read_file", "Read the file at path.", path="string")
WRITE = tool("write_file", "Create a file. content is the complete raw text.", path="string", content="string")
EDIT = tool("edit_file", "Replace one exact, unique full line. Omit the final newline.", path="string", old="string", new="string")
WRAP = tool("call_tool", "Call read_file or edit_file. input is the JSON object of arguments.", name="string", input="object")

CASES = [
    ("manifest", "package.json", "", 'Create an npm manifest with exactly name lantern, version 1.2.0, private true and scripts.test set to node --test.',
     '{"name":"lantern","version":"1.2.0","private":true,"scripts":{"test":"node --test"}}'),
    ("ports", "ports.json", "", "Create the JSON array of ports from 8080 up to 8082 inclusive.", "[8080,8081,8082]"),
    ("feature", "enabled.json", "", "Create a feature flag file containing just the JSON boolean true.", "true"),
    ("version", ".build-number", "", "Set the build number to 90210. Only write the digits.", "90210"),
    ("image", "icons.js", 'export const icon = "<image>";', "Rename the exported constant to placeholder without changing the value.",
     'export const placeholder = "<image>";'),
    ("prefix", "scanner.js", 'const opener = "<|";', "Make opener a named export using export const. Keep the literal identical.",
     'export const opener = "<|";'),
    ("video", "player.js", 'const poster = "<video>";', "Rename the constant to mediaTag, preserving its value.", 'const mediaTag = "<video>";'),
    ("bounds", "pager.py", "def pages(n, size):\n    return n // size",
     "Fix pages to return the ceiling for nonnegative item counts and positive page sizes using (n + size - 1) // size.",
     "def pages(n, size):\n    return (n + size - 1) // size"),
    ("totals", "totals.sql", "SELECT owner, COUNT(*) FROM jobs GROUP BY owner;",
     "Return job count per owner for successful jobs only. jobs has owner and status, success is status 'ok'.", None),
    ("wrap-quote", "paths.py", 'def clean(p):\n    return p.replace("/", "/")',
     "Fix clean to replace backslashes with forward slashes using str.replace. Keep double quotes.",
     'def clean(p):\n    return p.replace("\\\\", "/")'),
    ("wrap-format", "greet.py", 'def greet(record):\n    return "Hi"',
     "Return Hi, followed by one space and the name from record, e.g. Hi, Jo. Use a double-quoted f-string indexing record with a single-quoted key.",
     'def greet(record):\n    return f"Hi, {record[\'name\']}"'),
    ("wrap-filter", "active.sql", "SELECT id FROM tasks;",
     "Select only ids with state 'open' or 'blocked', ordered by id descending. tasks has id and state.", None),
    ("wrap-latest", "latest.sql", "SELECT id, state FROM changes WHERE state = 'open';",
     "Fix this SQLite report. changes(id, version, state) is a history. Include id and state only for ids whose latest version is open, ordered by id. Versions increase per id.", None),
    ("wrap-assets", "assets.json", '{"logo":{"svg":"<svg><image></image></svg>","path":"C:\\\\site\\\\logo.svg"},"lazy":false}',
     "Enable lazy loading and change only the basename logo.svg to header.svg. Preserve the embedded SVG and directory exactly.",
     '{"logo":{"svg":"<svg><image></image></svg>","path":"C:\\\\site\\\\header.svg"},"lazy":true}'),
    ("wrap-cli", "package.json", '{"name":"sample","scripts":{"test":"node --test","start":"node server.js --message \\"hello world\\""},"private":true}',
     "Add scripts.ci to run npm test followed by npm run build only if tests pass, using &&. Leave all existing fields unchanged.",
     '{"name":"sample","scripts":{"test":"node --test","start":"node server.js --message \\"hello world\\"","ci":"npm test && npm run build"},"private":true}'),
    ("wrap-billing", "billing.sql", "SELECT id, 0 AS balance FROM customers;",
     "Report each customers(id) id and total paid cents minus refunds, sorted by id, including customers with no activity. payments(customer, cents) and refunds(customer, cents) are independent, with duplicate amounts allowed.", None),
    ("wrap-ranking", "ranks.sql", "SELECT team, id FROM builds;",
     "For builds(team, id, elapsed, ok), return team and id of the two fastest passing builds per team. Passing means ok=1. Break ties by smaller id. Order by team, elapsed, id.", None),
    ("wrap-gaps", "gaps.sql", "SELECT device, seq FROM packets;",
     "For packets(device, seq), return each gap between observed integer sequence numbers as device, first_missing, last_missing. Ignore duplicate packets. Sort by device then first_missing.", None),
    ("wrap-retries", "retries.sql", "SELECT service, COUNT(*) FROM attempts GROUP BY service;",
     "attempts(service, job, attempt, ok) records a job's attempts in increasing attempt number. Return service, number of jobs which failed at least once and passed on their last attempt, ordered by service. Include services with zero recoveries. Job IDs are unique only inside a service. ok is 0 or 1.", None),
]


REPORTS = {
    "billing.sql": [(1, 78), (2, -5), (3, 0), (4, 77)],
    "ranks.sql": [("a", 4), ("a", 2), ("b", 1)],
    "gaps.sql": [("a", 3, 4), ("a", 6, 6), ("b", 11, 15)],
    "retries.sql": [("a", 2), ("b", 0), ("c", 1)],
}


def verify(path, expected):
    text = path.read_text().strip()
    if path.suffix == ".json":
        return json.dumps(json.loads(text), sort_keys=True) == json.dumps(json.loads(expected), sort_keys=True)
    if path.suffix == ".py":
        return ast.dump(ast.parse(text)) == ast.dump(ast.parse(expected))
    if path.suffix == ".sql":
        db = sqlite3.connect(":memory:")
        try:
            db.executescript("""
                CREATE TABLE jobs(owner,status);
                INSERT INTO jobs VALUES ('a','ok'),('b','fail'),('c','ok'),('a','ok'),('a','fail');
                CREATE TABLE tasks(id,state);
                INSERT INTO tasks VALUES (4,'open'),(5,'closed'),(1,'blocked'),(7,'blocked');
                CREATE TABLE changes(id,version,state);
                INSERT INTO changes VALUES (8,2,'open'),(8,1,'closed'),(4,1,'open'),(4,2,'closed'),(5,1,'open'),(5,2,'open');
                CREATE TABLE customers(id);
                INSERT INTO customers VALUES (2),(4),(1),(3);
                CREATE TABLE payments(customer,cents);
                INSERT INTO payments VALUES (1,50),(1,50),(4,77);
                CREATE TABLE refunds(customer,cents);
                INSERT INTO refunds VALUES (1,12),(2,5),(1,10);
                CREATE TABLE builds(team,id,elapsed,ok);
                INSERT INTO builds VALUES ('a',3,10,1),('a',5,9,0),('a',2,10,1),('a',4,9,1),('b',1,7,1),('c',6,6,0);
                CREATE TABLE packets(device,seq);
                INSERT INTO packets VALUES ('a',7),('b',10),('a',2),('a',5),('a',1),('b',16),('a',2),('c',2);
                CREATE TABLE attempts(service,job,attempt,ok);
                INSERT INTO attempts VALUES ('a',1,1,0),('a',1,2,0),('a',1,3,1),('a',2,1,1),('a',3,1,0),('a',3,2,1),
                    ('b',1,1,0),('b',1,2,1),('b',1,3,0),('b',2,1,1),('c',2,1,0),('c',2,2,1);
                PRAGMA query_only=ON;
            """)
            allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
            db.set_authorizer(lambda op, a, b, db, src: sqlite3.SQLITE_OK if op in allowed and
                              (op != sqlite3.SQLITE_FUNCTION or b in ("count", "max", "min", "sum", "total", "coalesce", "ifnull", "row_number", "rank", "dense_rank", "lag", "lead")) else sqlite3.SQLITE_DENY)
            db.set_progress_handler(lambda: 1, 5000)
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, 65536)
            answer = db.execute(text).fetchmany(10)
            if path.name in REPORTS:
                return answer == REPORTS[path.name]
            if path.name == "latest.sql":
                return answer == [(5, "open"), (8, "open")]
            return sorted(answer) == [('a', 2), ('c', 1)] if path.name == "totals.sql" else answer == [(7,), (4,), (1,)]
        finally:
            db.close()
    return text == expected


def chat(messages, tools, salt, stream, model):
    body = dict(model=model, messages=messages, tools=tools, stream=True, stream_options=dict(include_usage=True),
                chat_template_kwargs=dict(reasoning_effort="low"), temperature=0, seed=457, max_tokens=1536, cache_salt=salt)
    calls, usage, content, reasoning = {}, {}, "", ""
    for event in stream(body):
        usage = event.get("usage") or usage
        for choice in event.get("choices", []):
            delta = choice.get("delta") or {}
            content += delta.get("content") or ""
            reasoning += delta.get("reasoning") or delta.get("reasoning_content") or ""
            for part in delta.get("tool_calls") or []:
                call = calls.setdefault(part["index"], dict(type="function", id="", function=dict(name="", arguments="")))
                call["id"] = part.get("id") or call["id"]
                for field in ("name", "arguments"):
                    call["function"][field] += (part.get("function") or {}).get(field) or ""
    messages.append(dict(role="assistant", content=content or None, tool_calls=list(calls.values())))
    if reasoning:
        messages[-1]["reasoning"] = reasoning
    return list(calls.values()), usage["completion_tokens"]


def apply(path, fn, wrapped):
    name = fn["name"]
    args = json.loads(fn["arguments"])
    if wrapped:
        if name != "call_tool" or not isinstance(args, dict) or set(args) != {"name", "input"}:
            return "wrapper"
        name, args = args["name"], args["input"]
    if not isinstance(args, dict):
        return "invalid object"
    if args.get("path") != path.name:
        return "path"
    if not all(isinstance(s, str) for s in args.values()):
        return "string type"
    if name == "read_file" and path.exists() and len(args) == 1:
        return "read"
    if name == "write_file" and not path.exists() and set(args) == {"path", "content"}:
        path.write_text(args["content"])
        return "write"
    if name == "edit_file" and path.exists() and set(args) == {"path", "old", "new"}:
        lines = path.read_text().splitlines()
        if lines.count(args["old"]) != 1:
            return "exact match"
        lines[lines.index(args["old"])] = args["new"]
        path.write_text("\n".join(lines) + "\n")
        return "write"
    return "invalid tool"


def run(case, folder, stream, model):
    label, filename, source, task, expected = case
    path = folder / filename
    wrapped = label.startswith("wrap-")
    if source:
        path.write_text(source + "\n")
    instructions = "Implement the change with the tools. Read existing files first. Use exact full-line edits. No prose."
    if wrapped:
        instructions += " Use call_tool for read_file(path) and edit_file(path, old, new). Each argument is a string. Omit final newlines."
    messages = [dict(role="system", content=instructions), dict(role="user", content=f"{filename} ({'existing' if source else 'new'}): {task}")]
    tools = [WRAP] if wrapped else [READ, EDIT] if source else [WRITE]
    salt = secrets.token_hex(32)
    outcomes = []
    total = 0
    start = time.monotonic()
    for _ in range(3 if source else 2):
        calls, tokens = chat(messages, tools, salt, stream, model)
        total += tokens
        if not calls:
            outcomes.append("no call")
            break
        for call in calls:
            try:
                result = apply(path, call["function"], wrapped)
            except (ValueError, TypeError, KeyError):
                result = "invalid arguments"
            outcomes.append(result)
            message = path.read_text() if result == "read" else result
            messages.append(dict(role="tool", tool_call_id=call["id"], content=message))
        if "write" in outcomes:
            break
    try:
        passed = "write" in outcomes and (not source or "read" in outcomes) and verify(path, expected)
    except (SyntaxError, ValueError, TypeError, sqlite3.Error):
        passed = False
    return dict(task=label, passed=passed, calls=outcomes, tokens=total, seconds=round(time.monotonic()-start, 3))


def benchmark(stream, control, model):
    results = []
    first = control()
    profile = first["model"]
    window = first["context"]
    for case in CASES:
        state = control()
        if (state["profiles"][state["model"]]["id"] != model or state["context"] != window
                or state["busy"] or state["queued"]):
            raise RuntimeError("Load the chosen model on an idle service first")
        with tempfile.TemporaryDirectory() as folder:
            row = run(case, Path(folder), stream, model)
        after = control()
        if after["model"] != profile or after["context"] != window or after["busy"] or after["queued"]:
            raise RuntimeError("Another request interrupted the benchmark")
        row.update(model=model, context=window, parked=state["parked"])
        print(json.dumps(row), flush=True)
        results.append(row)
    print(json.dumps(dict(model=model, context=window, passed=sum(r["passed"] for r in results), cases=len(results),
                          seconds=round(sum(r["seconds"] for r in results), 3), tokens=sum(r["tokens"] for r in results),
                          median=statistics.median(r["seconds"] for r in results))))
