import json
import runpy
from pathlib import Path
from unittest.mock import patch

import xgrammar as xgr
from transformers import AutoTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser import ParserManager
from vllm.tool_parsers import ToolParserManager
from vllm.tool_parsers.muse_engine_tool_parser import MuseEngineToolParser


root = Path(__file__).parent
with patch("os.execvp"):
    template = runpy.run_path(str(root / "draft-start.py"))["muse_template"](Path("/model"))
tok = AutoTokenizer.from_pretrained("/model", local_files_only=True)
ToolParserManager.import_tool_parser(str(root / "roko_muse.py"))
parser = ParserManager.get_parser(tool_parser_name="roko_muse", reasoning_parser_name="muse",
                                  enable_auto_tools=True, model_name="/model", tokenizer=tok)
assert issubclass(parser.tool_parser_cls, MuseEngineToolParser)
fields = {"source": "string", "number": "string", "boolean": "string", "array": "string", "nil": "string",
          "count": "integer", "enabled": "boolean", "args": "array", "meta": "object"}
expected = {"source": '{\n  "version": "1.0.0"\n}\n', "number": "90210", "boolean": "true", "array": "[1,2]", "nil": "null",
            "count": 12, "enabled": True, "args": [1, 2], "meta": {"id": "007"}}


def tool(name, types):
    props = {k: {"type": v} for k, v in types.items()}
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": props}}}


def request(tools, **kwargs):
    req = ChatCompletionRequest(model="muse", messages=[{"role": "user", "content": "test"}],
                                tools=tools, stream=True, **kwargs)
    p = parser(tok, req.tools, chat_template_kwargs={"reasoning_effort": "low"})
    return p, p.adjust_request(req)


def stream(data, size):
    p, req = request([tool("fixture", fields)])
    assert req.structured_outputs is None
    tokens = tok.encode(data, add_special_tokens=False)
    prompt = tok.encode("<|start|>assistant", add_special_tokens=False)
    calls = {}
    for i in range(0, len(tokens), size):
        ids = tokens[i:i + size]
        d = p.parse_delta(tok.decode(ids, skip_special_tokens=False), ids, req, prompt, finished=i + size >= len(tokens))
        for c in d.tool_calls if d and d.tool_calls else []:
            calls[c.index] = calls.get(c.index, "") + (c.function.arguments or "")
    return [json.loads(v) for v in calls.values()]


params = "".join(f'<atem:parameter name="{k}">{v if isinstance(v, str) else json.dumps(v)}</atem:parameter>\n'
                 for k, v in expected.items())
call = ' to=fixture<|message|><atem:function_calls>\n<atem:invoke name="fixture">\n' + params + '</atem:invoke>\n</atem:function_calls>'
for width in (1, 13):
    assert stream(call + "<|eot|>", width) == [expected]
    assert stream(call + "<|eom|><|start|>assistant" + call + "<|eot|>", width) == [expected, expected]
print("PASS streamed Muse strings, typed parameters and parallel tools")

literal = '<| <|thought|> <image> <video> <section> <|start'
real = [t["content"] for t in json.loads(Path("/model/tokenizer.json").read_bytes())["added_tokens"] if t["special"]]
messages = [
    {"role": "user", "content": [{"type": "text", "text": literal}, {"type": "image"}]},
    {"role": "assistant", "tool_calls": [{"id": "id", "function": {"name": "read", "arguments": {"path": literal}}}]},
    {"role": "tool", "tool_call_id": "id", "content": literal + "\n" + "".join(real)},
]
out = tok.apply_chat_template(messages, chat_template=template, tokenize=False, add_generation_prompt=True)
assert out.count(literal) == 3 and out.count("<|patch|>") == 1
assert "".join(t.replace("<|", "< |") for t in real) in out
assert out.endswith("<|start|>assistant")
ordinary = [{"role": "user", "content": "Read the latest file and explain its contents."}]
assert tok.apply_chat_template(ordinary, chat_template=template, tokenize=False) == tok.apply_chat_template(ordinary, tokenize=False)
print("PASS literal file text, tool arguments, real image placeholder and all reserved tokens")

wrapper = tool("call_tool", {"name": "string", "input": "object"})
assert request([wrapper], tool_choice="none")[1].structured_outputs is None
assert request([wrapper], response_format={"type": "json_object"})[1].structured_outputs is None
assert request([wrapper, tool("other", {"input": "string"})])[1].structured_outputs is None
req = request([wrapper, tool("other", {"query": "string"})])[1]
grammar = req.structured_outputs.structural_tag
assert req.extract_structured_outputs().structural_tag == grammar and not req.skip_special_tokens
compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tok))
compiled = compiler.compile_structural_tag(grammar)


def accepts(text):
    match = xgr.GrammarMatcher(compiled)
    return all(match.accept_token(t) for t in tok.encode(text, add_special_tokens=False)) and match.accept_token(tok.eos_token_id)


def wrapped(value):
    return '<atem:parameter name="input">' + value + '</atem:parameter>\n</atem:invoke>'


assert accepts(" to=user<|message|>Free-form response with {braces}")
assert accepts(wrapped(json.dumps(expected)) + wrapped("{}"))
for bad in ['{"a":1 "b":2}', '{"a":"unterminated', '[]', '"quoted"', 'null']:
    assert not accepts(wrapped(bad))
print("PASS constrained nested JSON, conflicting tools and client response formats")
