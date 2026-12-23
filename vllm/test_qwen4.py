import hashlib
import json
import runpy
from pathlib import Path

from transformers import AutoTokenizer
from vllm.reasoning import ReasoningParserManager
from vllm.tool_parsers import ToolParserManager


runpy.run_path(str(Path(__file__).with_name("qwen4-start.py")))
root = Path("/model")
for name, digest in {
    "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    "processing_qwen4.py": "8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8",
    "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
}.items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest

tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=True)
assert ToolParserManager.get_tool_parser("qwen4")
assert ReasoningParserManager.get_reasoning_parser("qwen4")
literal = 'const opener = "<|" + "<image>";'
messages = [
    dict(role="user", content="Edit code"),
    dict(role="assistant", content="", tool_calls=[dict(
        id="op", type="function", function=dict(name="read_file", arguments=json.dumps(dict(path="code.js"))))]),
    dict(role="tool", tool_call_id="op", content=literal),
]
tools = [dict(type="function", function=dict(name="read_file", parameters=dict(
    type="object", properties=dict(path=dict(type="string")), required=["path"])))]
for level in ("off", "low", "high", "xhigh"):
    options = dict(enable_thinking=False) if level == "off" else dict(reasoning_effort=level)
    ids = tokenizer.apply_chat_template(messages, tools=tools, tokenize=True, add_generation_prompt=True, **options)
    text = tokenizer.decode(ids)
    assert literal in text and "<function=read_file>" in text and "code.js" in text
    assert text.rstrip().endswith("<think></think>" if level == "off" else "<think>")
print("PASS Qwen4 source pins, parsers, tool history, literal source text and thinking levels")
