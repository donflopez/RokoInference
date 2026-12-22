import json

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.sampling_params import StructuredOutputsParams
from vllm.tool_parsers import ToolParserManager
from vllm.tool_parsers.muse_engine_tool_parser import MuseEngineToolParser


BEGIN = '<atem:parameter name="input">'
INPUT_FORMAT = json.dumps({
    "type": "structural_tag",
    "format": {
        "type": "triggered_tags",
        "triggers": [BEGIN],
        "tags": [{
            "type": "tag",
            "begin": BEGIN,
            "content": {"type": "json_schema", "json_schema": {"type": "object", "additionalProperties": True}},
            "end": "</atem:parameter>",
        }],
    },
})


def needs_object(request):
    if not isinstance(request, ChatCompletionRequest) or request.tool_choice != "auto":
        return False
    if request.structured_outputs is not None or request.response_format is not None:
        return False
    wrapper = False
    for tool in request.tools or []:
        function = getattr(tool, "function", None)
        if function is None:
            return False
        properties = (function.parameters or {}).get("properties") or {}
        if not isinstance(properties, dict):
            return False
        if "input" in properties:
            field = properties["input"]
            if not isinstance(field, dict) or field.get("type") != "object":
                return False
            wrapper |= function.name == "call_tool"
    return wrapper


class RokoMuseToolParser(MuseEngineToolParser):
    def adjust_request(self, request):
        request = super().adjust_request(request)
        if needs_object(request):
            request.structured_outputs = StructuredOutputsParams(structural_tag=INPUT_FORMAT)
        return request


ToolParserManager.register_module(name="roko_muse", module=RokoMuseToolParser)
