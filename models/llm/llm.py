import base64
import json
import logging
import os
import re
import tempfile
import time
from collections.abc import Generator, Iterator, Sequence
from contextlib import suppress
from typing import Any, List, Mapping, Optional, Tuple, TypeVar, Union

import requests
from dify_plugin.entities.model.llm import (
    LLMResult,
    LLMResultChunk,
    LLMResultChunkDelta,
)
from dify_plugin.entities.model.message import (
    AssistantPromptMessage,
    ImagePromptMessageContent,
    MultiModalPromptMessageContent,
    PromptMessage,
    PromptMessageContent,
    PromptMessageContentType,
    PromptMessageContentUnionTypes,
    PromptMessageRole,
    PromptMessageTool,
    SystemPromptMessage,
    TextPromptMessageContent,
    ToolPromptMessage,
    UserPromptMessage,
)
from dify_plugin.errors.model import (
    CredentialsValidateFailedError,
    InvokeBadRequestError,
    InvokeConnectionError,
    InvokeError,
    InvokeServerUnavailableError,
)
from dify_plugin.interfaces.model.large_language_model import LargeLanguageModel
from google import genai
from google.genai import errors, types
from google.oauth2 import service_account

from .utils import UNSUPPORTED_DOCUMENT_TYPES, UNSUPPORTED_EXTENSIONS, FileCache

file_cache = FileCache()

SCOPES = [
    "https://www.googleapis.com/auth/cloud-platform",
    "https://www.googleapis.com/auth/generative-language",
]

# Registry for explicit context-cache management: cache_key -> (cache_name, expire_timestamp)
_explicit_cache_registry: dict[str, tuple[str, float]] = {}

# Marker inserted by the Dify prompt code (main.py) to delimit the stable
# file-content prefix (before the marker) from the dynamic query content
# (after the marker).  _apply_explicit_cache splits on this string so that
# only the stable prefix is placed into the Gemini context cache.
_CACHE_BOUNDARY = "===CACHE_BOUNDARY==="

_MMC = TypeVar("_MMC", bound=MultiModalPromptMessageContent)

IMAGE_GENERATION_MODELS = {
    "gemini-2.5-flash-image",
    "gemini-3-pro-image-preview",
}

# https://ai.google.dev/gemini-api/docs/thought-signatures#faqs
DEFAULT_THOUGHT_SIGNATURE: bytes = b"skip_thought_signature_validator"


class GoogleLargeLanguageModel(LargeLanguageModel):
    is_thinking = None

    def _convert_messages_to_prompt(self, messages: list[PromptMessage]) -> str:
        """
        Format a list of messages into a full prompt for the Google model

        :param messages: List of PromptMessage to combine.
        :return: Combined string with necessary human_prompt and ai_prompt tags.
        """
        messages = messages.copy()
        text = "".join(
            (self._convert_one_message_to_text(message) for message in messages)
        )
        return text.rstrip()

    @staticmethod
    def _convert_tools_to_gemini_tool(tools: list[PromptMessageTool]) -> types.Tool:
        """
        Convert tool messages to google-genai's Tool Type.

        :param tools: tool messages
        :return: Gemini tools
        """
        function_declarations = []
        for tool in tools:
            properties = {}
            for key, value in tool.parameters.get("properties", {}).items():
                property_def = {
                    "type": "STRING",
                    "description": value.get("description", ""),
                }
                if "enum" in value:
                    property_def["enum"] = value["enum"]
                properties[key] = property_def

            if properties:
                parameters = types.Schema(
                    type=types.Type.OBJECT,
                    properties=properties,
                    required=tool.parameters.get("required", []),
                )
            else:
                parameters = None

            functions = types.FunctionDeclaration(
                name=tool.name, parameters=parameters, description=tool.description
            )
            function_declarations.append(functions)

        return types.Tool(function_declarations=function_declarations)

    @staticmethod
    def _convert_one_message_to_text(message: PromptMessage) -> str:
        """
        Convert a single message to a string.

        :param message: PromptMessage to convert.
        :return: String representation of the message.
        """
        human_prompt = "\n\nuser:"
        ai_prompt = "\n\nmodel:"
        content = message.content
        if isinstance(content, list):
            content = "".join(
                (c.data for c in content if c.type != PromptMessageContentType.IMAGE)
            )
        if isinstance(message, UserPromptMessage):
            message_text = f"{human_prompt} {content}"
        elif isinstance(message, AssistantPromptMessage):
            message_text = f"{ai_prompt} {content}"
        elif isinstance(message, SystemPromptMessage | ToolPromptMessage):
            message_text = f"{human_prompt} {content}"
        else:
            raise ValueError(f"Got unknown type {message}")
        return message_text

    @staticmethod
    def _get_file_data(
            message_content: _MMC, file_server_url_prefix: str | None = None
    ) -> Tuple[bytes, str]:
        """
        获取文件数据和 MIME 类型，用于内联方式处理

        :param message_content: 消息内容
        :param file_server_url_prefix: 文件服务器 URL 前缀
        :return: (文件数据，MIME 类型)
        """
        if message_content.base64_data:
            file_content = base64.b64decode(message_content.base64_data)
        else:
            try:
                file_url = message_content.url
                if not file_url:
                    raise ValueError("File URL is missing in message content.")
                if file_server_url_prefix:
                    file_url = f"{file_server_url_prefix.rstrip('/')}/files{message_content.url.split('/files')[-1]}"
                if not file_url.startswith(("https", "http://")):
                    raise ValueError(
                        "Set FILES_URL env first! Or provide an absolute URL."
                    )
                response: requests.Response = requests.get(file_url)
                response.raise_for_status()
                file_content = response.content
            except requests.exceptions.RequestException as ex:
                raise ValueError(f"Failed to fetch data from url {file_url}") from ex
            except (ValueError, AttributeError) as ex:
                raise ValueError(
                    f"Failed to process file URL: {message_content.url}"
                ) from ex

        pending_mime_type = message_content.mime_type

        with suppress(Exception):
            if (
                    message_content.type == PromptMessageContentType.DOCUMENT
                    and message_content.format in ["md"]
            ):
                pending_mime_type = "text/markdown"

        return file_content, pending_mime_type

    @staticmethod
    def _upload_file_content_to_google(
            message_content: _MMC,
            genai_client: genai.Client,
            file_server_url_prefix: str | None = None,
    ) -> Tuple[str, str]:
        key = f"{message_content.type.value}:{hash(message_content.data)}"
        if file_cache.exists(key):
            value = file_cache.get(key).split(";")
            return value[0], value[1]

        with tempfile.NamedTemporaryFile(delete=False) as temp_file:
            if message_content.base64_data:
                file_content = base64.b64decode(message_content.base64_data)
                temp_file.write(file_content)
            else:
                try:
                    file_url = message_content.url
                    if file_server_url_prefix:
                        file_url = f"{file_server_url_prefix.rstrip('/')}/files{message_content.url.split('/files')[-1]}"
                    if not file_url.startswith("https://") and not file_url.startswith(
                            "http://"
                    ):
                        raise ValueError("Set FILES_URL env first!")
                    response: requests.Response = requests.get(file_url)
                    response.raise_for_status()
                    temp_file.write(response.content)
                except Exception as ex:
                    raise ValueError(f"Failed to fetch data from url {file_url} {ex}")
            temp_file.flush()

        pending_mime_type = message_content.mime_type

        with suppress(Exception):
            if (
                    message_content.type == PromptMessageContentType.DOCUMENT
                    and message_content.format in ["md"]
            ):
                pending_mime_type = "text/markdown"

        file = genai_client.files.upload(
            file=temp_file.name,
            config=types.UploadFileConfig(mime_type=pending_mime_type),
        )

        while file.state.name == "PROCESSING":
            time.sleep(5)
            file = genai_client.files.get(name=file.name)

        # google will delete your upload files in 2 days.
        file_cache.setex(key, 47 * 60 * 60, f"{file.uri};{file.mime_type}")

        try:
            os.unlink(temp_file.name)
        except PermissionError:
            # windows may raise permission error
            pass

        return file.uri, file.mime_type

    @staticmethod
    def _render_grounding_source(grounding_metadata: types.GroundingMetadata) -> str:
        """
        Render google search source links
        """
        if not grounding_metadata or not grounding_metadata.grounding_chunks:
            return ""

        result = "\n\n**Search Sources:**\n"
        for index, entry in enumerate(grounding_metadata.grounding_chunks, start=1):
            result += f"{index}. [{entry.web.title}]({entry.web.uri})\n"
        return result

    @property
    def _invoke_error_mapping(self) -> dict[type[InvokeError], list[type[Exception]]]:
        """
        Map model invoke error to unified error
        """
        return {
            InvokeConnectionError: [errors.APIError, errors.ClientError],
            InvokeServerUnavailableError: [errors.ServerError],
            InvokeBadRequestError: [
                errors.ClientError,
                errors.UnknownFunctionCallArgumentError,
                errors.UnsupportedFunctionError,
                errors.FunctionInvocationError,
            ],
        }

    @staticmethod
    def _calculate_tokens_from_usage_metadata(
            usage_metadata: types.GenerateContentResponseUsageMetadata | None,
    ) -> tuple[int, int]:
        """
        Calculate prompt and completion tokens from usage metadata.

        :param usage_metadata: Usage metadata from Gemini response
        :return: Tuple of (prompt_tokens, completion_tokens)
        """
        if not usage_metadata:
            return 0, 0

        # The pricing of tokens varies depending on the input modality.
        prompt_tokens_standard = 0

        # [ Pricing ]
        # https://ai.google.dev/gemini-api/docs/pricing?hl=zh-cn#gemini-2.5-pro
        # FIXME: Currently, Dify's pricing model cannot cover the tokens of multimodal resources
        # FIXME: Unable to track caching, Grounding, Live API
        if usage_metadata.prompt_tokens_details:
            for _mtc in usage_metadata.prompt_tokens_details:
                if _mtc.modality in [
                    types.MediaModality.TEXT,
                    types.MediaModality.IMAGE,
                    types.MediaModality.VIDEO,
                    types.MediaModality.MODALITY_UNSPECIFIED,
                    types.MediaModality.AUDIO,
                    types.MediaModality.DOCUMENT,
                ]:
                    prompt_tokens_standard += _mtc.token_count

        # Number of tokens present in thoughts output.
        thoughts_token_count = usage_metadata.thoughts_token_count or 0
        # Number of tokens in the response(s).
        candidates_token_count = usage_metadata.candidates_token_count or 0
        # The reasoning content and final answer of the Gemini model are priced using the same standard.
        completion_tokens = thoughts_token_count + candidates_token_count
        # The `prompt_tokens` includes the historical conversation QA plus the current input.
        prompt_tokens = prompt_tokens_standard

        return prompt_tokens, completion_tokens

    @staticmethod
    def _set_chat_parameters(
            *,
            config: types.GenerateContentConfig,
            model_parameters: Mapping[str, Any],
            stop: List[str] | None = None,
    ) -> None:
        if "json_schema" in model_parameters:
            config.response_mime_type = "application/json"
            if schema := model_parameters.get("json_schema"):
                try:
                    schema = json.loads(schema)
                except (TypeError, ValueError) as exc:
                    raise InvokeError("Invalid JSON Schema") from exc
                config.response_schema = schema

        if stop:
            config.stop_sequences = stop

        config.top_p = model_parameters.get("top_p", None)
        config.top_k = model_parameters.get("top_k", None)
        config.temperature = model_parameters.get("temperature", None)
        config.max_output_tokens = model_parameters.get("max_output_tokens", None)

        if media_resolution := model_parameters.get("media_resolution", ""):
            if media_resolution in ["Default"]:
                config.media_resolution = (
                    types.MediaResolution.MEDIA_RESOLUTION_UNSPECIFIED
                )
            elif media_resolution in ["Low"]:
                config.media_resolution = types.MediaResolution.MEDIA_RESOLUTION_LOW
            elif media_resolution in ["Medium"]:
                config.media_resolution = types.MediaResolution.MEDIA_RESOLUTION_MEDIUM
            elif media_resolution in ["High"]:
                config.media_resolution = types.MediaResolution.MEDIA_RESOLUTION_HIGH

    @staticmethod
    def _set_image_config(
            *,
            config: types.GenerateContentConfig,
            model_parameters: Mapping[str, Any],
            model: str,
    ):
        if model not in IMAGE_GENERATION_MODELS:
            return

        aspect_ratio = model_parameters.get("aspect_ratio")
        if (
                not aspect_ratio
                or not isinstance(aspect_ratio, str)
                or aspect_ratio
                not in [
            "1:1",
            "2:3",
            "3:2",
            "3:4",
            "4:3",
            "4:5",
            "5:4",
            "9:16",
            "16:9",
            "21:9",
        ]
        ):
            aspect_ratio = None

        resolution = model_parameters.get("resolution")
        if (
                not resolution
                or not isinstance(resolution, str)
                or resolution not in ["1K", "2K", "4K"]
        ):
            resolution = None

        config.image_config = types.ImageConfig(
            image_size=resolution, aspect_ratio=aspect_ratio
        )

    @staticmethod
    def _set_thinking_config(
            *,
            config: types.GenerateContentConfig,
            model_parameters: Mapping[str, Any],
            model_name: str,
    ) -> None:
        # FIXME: 2025-08-21
        # This blacklist is a temporary workaround. A more robust solution is needed
        # to handle how `thinking_config` is applied to different models.
        #
        # The final solution should:
        # 1. Clearly define which models are incompatible with dynamic `thinking_config` changes,
        #    improving on the current prefix-based blacklist.
        # 2. Prevent errors for upcoming mixed-mode models (e.g., `nano-banana`) when
        #    `thinking_config` is set.
        # 3. Gracefully handle models that either don't support thinking mode switching
        #    (e.g., `gemini-2.5-pro`) or lack thinking mode entirely (e.g., `gemini-2.0-flash`),
        #    instead of causing an immediate error.
        blacklist_thinking_prefix = IMAGE_GENERATION_MODELS
        for _prefix in blacklist_thinking_prefix:
            if model_name.startswith(_prefix):
                return

        include_thoughts = model_parameters.get("include_thoughts", None)
        thinking_budget = model_parameters.get("thinking_budget", None)
        thinking_mode = model_parameters.get("thinking_mode", None)
        thinking_level = model_parameters.get("thinking_level", None)

        # Must be explicitly handled here, where the three states True, False, and None each have specific meanings.
        if thinking_mode is None:
            if isinstance(thinking_budget, int) and thinking_budget == 0:
                thinking_budget = -1
        elif thinking_mode is False:
            thinking_budget = 0
        elif thinking_mode:
            if (isinstance(thinking_budget, int) and thinking_budget == 0) or (
                    thinking_budget is None
            ):
                thinking_budget = -1

        if isinstance(thinking_level, str):
            level_map = {
                "Minimal": types.ThinkingLevel.MINIMAL,
                "Low": types.ThinkingLevel.LOW,
                "Medium": types.ThinkingLevel.MEDIUM,
                "High": types.ThinkingLevel.HIGH,
            }
            thinking_level = level_map.get(
                thinking_level, types.ThinkingLevel.THINKING_LEVEL_UNSPECIFIED
            )
        if not isinstance(thinking_level, types.ThinkingLevel):
            thinking_level = None

        config.thinking_config = types.ThinkingConfig(
            include_thoughts=include_thoughts,
            thinking_budget=thinking_budget,
            thinking_level=thinking_level,
        )

    @staticmethod
    def _set_response_modalities(
            *, config: types.GenerateContentConfig, model_name: str
    ) -> None:
        if model_name in IMAGE_GENERATION_MODELS:
            config.response_modalities = [
                types.Modality.TEXT.value,
                types.Modality.IMAGE.value,
            ]
        elif model_name in [
            "models/gemini-2.5-flash-preview-native-audio-dialog",
            "models/gemini-2.5-flash-exp-native-audio-thinking-dialog",
            "models/gemini-2.5-flash-live-preview",
            "models/gemini-2.0-flash-live-001",
        ]:
            config.response_modalities = [types.Modality.AUDIO.value]

    @staticmethod
    def _validate_feature_compatibility(
            model_parameters: Mapping[str, Any],
            tools: Optional[list[PromptMessageTool]] = None,
    ) -> dict[str, Any]:
        """
        Validate that the requested features are compatible with each other.

        Feature compatibility rules:
        1. Structured output (json_schema) is exclusive - cannot be used with any other feature
        2. url_context and grounding can be used together
        3. url_context and code_execution cannot be used together
        4. grounding and code_execution can be used together
        5. When custom tools (function calling) are provided, automatically disable
           tool-use features (grounding, url_context, code_execution) to avoid conflicts

        :param model_parameters: Model parameters containing feature flags
        :param tools: Custom tools defined by the user
        :return: Adjusted model parameters dictionary
        :raises InvokeError: If incompatible features are enabled
        """
        # Create a mutable copy of model_parameters
        adjusted_params = dict(model_parameters)

        # Rule 5: When custom tools are provided, disable tool-use features
        # to prevent "Tool use with function calling is unsupported" error
        if tools:
            if adjusted_params.get("grounding"):
                logging.debug("Disabling grounding due to custom tools presence")
                adjusted_params["grounding"] = False
            if adjusted_params.get("url_context"):
                logging.debug("Disabling url_context due to custom tools presence")
                adjusted_params["url_context"] = False
            if adjusted_params.get("code_execution"):
                logging.debug("Disabling code_execution due to custom tools presence")
                adjusted_params["code_execution"] = False

        # Extract feature flags for validation
        features = {
            "json_schema": bool(adjusted_params.get("json_schema")),
            "grounding": bool(adjusted_params.get("grounding")),
            "url_context": bool(adjusted_params.get("url_context")),
            "code_execution": bool(adjusted_params.get("code_execution")),
            "tools": bool(tools),
        }

        # Get list of enabled features for logging
        enabled_features = [name for name, enabled in features.items() if enabled]

        # Early return if no features are enabled
        if not enabled_features:
            return adjusted_params

        # Rule 1: json_schema is mutually exclusive with all other features
        if features["json_schema"] and len(enabled_features) > 1:
            other_features = [f for f in enabled_features if f != "json_schema"]
            raise InvokeError(
                f"Structured output (json_schema) cannot be used with: {', '.join(other_features)}"
            )

        # Rule 3: url_context and code_execution cannot be used together
        if features["url_context"] and features["code_execution"]:
            raise InvokeError(
                "`url_context` and `code_execution` cannot be enabled simultaneously"
            )

        # Log enabled features for debugging
        if enabled_features:
            logging.debug(f"Enabled Gemini features: {', '.join(enabled_features)}")

        return adjusted_params

    def _set_tool_calling(
            self,
            *,
            config: types.GenerateContentConfig,
            model_parameters: Mapping[str, Any],
            tools: List[PromptMessageTool] | None = None,
    ) -> None:
        config.tools = []

        if model_parameters.get("grounding"):
            config.tools.append(types.Tool(google_search=types.GoogleSearch()))

        if model_parameters.get("url_context"):
            config.tools.append(types.Tool(url_context=types.UrlContext()))

        if model_parameters.get("code_execution"):
            config.tools.append(types.Tool(code_execution=types.ToolCodeExecution()))

        if tools:
            config.tools.append(self._convert_tools_to_gemini_tool(tools))

    def _build_gemini_contents(
            self,
            prompt_messages: list[PromptMessage],
            genai_client: genai.Client,
            config: types.GenerateContentConfig,
            file_server_url_prefix: str | None = None,
            model_parameters: Mapping[str, Any] | None = None,
    ) -> List[types.Content]:
        """
        Build Gemini contents from prompt messages with proper role alternation

        :param prompt_messages: list of prompt messages
        :param genai_client: Google GenAI client
        :param config: GenerateContentConfig object
        :param file_server_url_prefix: optional file server URL prefix
        :param model_parameters: model parameters dictionary
        :return: list of Gemini Content objects ready for use
        """
        contents = []

        for msg in prompt_messages:
            content = self._format_message_to_gemini_content(
                msg, genai_client, config, file_server_url_prefix, model_parameters
            )
            if not content:
                continue

            # Merge consecutive messages with same role for proper alternation
            if contents and contents[-1].role == content.role:
                contents[-1].parts.extend(content.parts)
            else:
                contents.append(content)
        return contents

    def _format_message_to_gemini_content(
            self,
            message: PromptMessage,
            genai_client: genai.Client,
            config: types.GenerateContentConfig,
            file_server_url_prefix: str | None = None,
            model_parameters: Mapping[str, Any] | None = None,
    ) -> types.Content | None:
        """
        Format a single message into Contents for Google GenAI SDK

        :param message: one PromptMessage
        :param genai_client: Google GenAI client
        :param config: GenerateContentConfig object
        :param file_server_url_prefix: optional file server URL prefix
        :param model_parameters: model parameters dictionary
        :return: Gemini Content representation of message
        """

        def _build_text_parts(
                _content: str | TextPromptMessageContent, *, is_assistant_tree: bool = False
        ) -> List[types.Part]:
            text_parts = []
            if isinstance(_content, TextPromptMessageContent):
                _content = _content.data
            if message.role == PromptMessageRole.ASSISTANT:
                _content = re.sub(
                    r"^<think>.*?</think>\s*", "", _content, count=1, flags=re.DOTALL
                )
            if _content:
                _unverified_part = types.Part.from_text(text=_content)
                if is_assistant_tree:
                    _unverified_part.thought_signature = DEFAULT_THOUGHT_SIGNATURE
                text_parts.append(_unverified_part)
            return text_parts

        # Helper function to build parts from content
        def build_parts(
                content: str | List[PromptMessageContentUnionTypes],
                *,
                is_assistant_tree: bool = False,
        ) -> List[types.Part]:
            if isinstance(content, str):
                return _build_text_parts(content, is_assistant_tree=is_assistant_tree)

            parts_ = []
            for obj in content:
                if obj.type == PromptMessageContentType.TEXT:
                    parts_.extend(
                        _build_text_parts(obj, is_assistant_tree=is_assistant_tree)
                    )
                else:
                    # Filter files based on type and supported formats
                    should_upload = True

                    if obj.type == PromptMessageContentType.DOCUMENT:
                        # For documents: use blacklist (skip unsupported types)
                        if obj.mime_type in UNSUPPORTED_DOCUMENT_TYPES:
                            should_upload = False
                        # Additional check by file extension
                        if obj.format and obj.format.lower() in UNSUPPORTED_EXTENSIONS:
                            should_upload = False

                    # Upload only if the file type is supported
                    if should_upload:
                        # 检查是否启用内联文件模式（默认使用 Files API）
                        use_inline_file = (
                            model_parameters.get("use_inline_file", False)
                            if model_parameters
                            else False
                        )

                        if use_inline_file:
                            # 使用内联方式：直接将文件数据内嵌在请求中
                            file_data, mime_type = self._get_file_data(
                                obj, file_server_url_prefix
                            )
                            _unverified_part = types.Part.from_bytes(
                                data=file_data, mime_type=mime_type
                            )
                            if is_assistant_tree:
                                _unverified_part.thought_signature = (
                                    DEFAULT_THOUGHT_SIGNATURE
                                )
                            parts_.append(_unverified_part)
                        else:
                            # 使用 Files API 方式：上传文件到 Google，然后使用 URI 引用
                            uri, mime_type = self._upload_file_content_to_google(
                                obj, genai_client, file_server_url_prefix
                            )
                            _unverified_part = types.Part.from_uri(
                                file_uri=uri, mime_type=mime_type
                            )
                            if is_assistant_tree:
                                _unverified_part.thought_signature = (
                                    DEFAULT_THOUGHT_SIGNATURE
                                )
                            parts_.append(_unverified_part)
                    else:
                        # Log skipped files for debugging
                        logging.debug(
                            f"Skipping unsupported file: type={obj.type}, "
                            f"mime_type={obj.mime_type}, format={obj.format}"
                        )
            return parts_

        # Process different message types
        if isinstance(message, UserPromptMessage):
            return types.Content(role="user", parts=build_parts(message.content))

        elif isinstance(message, AssistantPromptMessage):
            parts = []

            # Handle text content (remove thinking tags)
            if message.content:
                part = build_parts(message.content, is_assistant_tree=True)
                if part:
                    parts.extend(part)

            # Handle tool calls
            # https://ai.google.dev/gemini-api/docs/function-calling?hl=zh-cn&example=chart#how-it-works
            if message.tool_calls:
                call = message.tool_calls[0]
                _unsafe_part = types.Part.from_function_call(
                    name=call.function.name, args=json.loads(call.function.arguments)
                )
                _unsafe_part.thought_signature = DEFAULT_THOUGHT_SIGNATURE
                parts.append(_unsafe_part)

            # Filter out assistant messages with empty parts to avoid invalid requests
            if not parts:
                return None

            return types.Content(role="model", parts=parts)

        elif isinstance(message, SystemPromptMessage):
            # String content -> system instruction
            if isinstance(message.content, str):
                config.system_instruction = message.content
                return None

            # List content -> convert to user message (Files[] compatibility)
            if isinstance(message.content, list):
                return types.Content(role="user", parts=build_parts(message.content))

        elif isinstance(message, ToolPromptMessage):
            return types.Content(
                # The role `function` does not exist.
                # https://googleapis.github.io/python-genai/genai.html#genai.types.Content.role
                role="user",
                parts=[
                    types.Part.from_function_response(
                        name=message.name, response={"response": message.content}
                    )
                ],
            )

        else:
            raise ValueError(f"Unknown message type: {type(message).__name__}")

    def _handle_generate_response(
            self,
            model: str,
            credentials: dict,
            response: types.GenerateContentResponse,
            prompt_messages: list[PromptMessage],
    ) -> LLMResult:
        """
        Handle llm response

        :param model: model name
        :param credentials: credentials
        :param response: response
        :param prompt_messages: prompt messages
        :return: llm response
        """
        # transform assistant message to prompt message
        # Always use _parse_parts to ensure consistent response format (list of PromptMessageContent)
        # This fixes the "'str' object has no attribute 'get'" error that occurs when
        # downstream code expects structured content but receives a plain string
        parts = response.candidates[0].content.parts if response.candidates[0].content else []
        assistant_prompt_message = self._parse_parts(parts)

        # calculate num tokens
        prompt_tokens, completion_tokens = self._calculate_tokens_from_usage_metadata(
            response.usage_metadata
        )

        # Fallback to manual calculation if tokens are not available
        if prompt_tokens == 0 or completion_tokens == 0:
            prompt_tokens = self.get_num_tokens(model, credentials, prompt_messages)
            completion_tokens = self.get_num_tokens(
                model, credentials, [assistant_prompt_message]
            )

        # transform usage
        # copy credentials to avoid modifying the original dict
        usage = self._calc_response_usage(
            model=model,
            credentials=dict(credentials),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

        # transform response
        return LLMResult(
            model=model,
            prompt_messages=prompt_messages,
            message=assistant_prompt_message,
            usage=usage,
        )

    def _handle_generate_stream_response(
            self,
            model: str,
            credentials: dict,
            response: Iterator[types.GenerateContentResponse],
            prompt_messages: list[PromptMessage],
            genai_client: genai.Client,
    ) -> Generator[LLMResultChunk]:
        """
        Handle llm stream response

        # -- Usage Sample -- #
        chunk.usage_metadata=GenerateContentResponseUsageMetadata(
          candidates_token_count=58,
          prompt_token_count=24,
          prompt_tokens_details=[
            ModalityTokenCount(
              modality=<MediaModality.TEXT: 'TEXT'>,
              token_count=24
            ),
          ],
          thoughts_token_count=862,
          total_token_count=944
        )

        :param model: model name
        :param credentials: credentials
        :param response: response
        :param prompt_messages: prompt messages
        :param genai_client: genai client to keep alive during streaming
        :return: llm response chunk generator result
        """
        # Keep a reference to the client to prevent it from being garbage collected
        # while the generator is still active
        _client_ref = genai_client

        index = -1
        self.is_thinking = False

        for chunk in response:
            if (
                    not chunk.candidates
                    or not chunk.candidates[0].content
                    or (
                    not chunk.candidates[0].content.parts
                    and not chunk.candidates[0].finish_reason
            )
            ):
                continue
            candidate = chunk.candidates[0]
            parts = candidate.content.parts if candidate.content else []
            message = self._parse_parts(parts)

            index += len(parts) if parts else 0

            # if the stream is not finished, yield the chunk
            if not candidate.finish_reason:
                yield LLMResultChunk(
                    model=model,
                    prompt_messages=list(prompt_messages),
                    delta=LLMResultChunkDelta(index=index, message=message),
                )
            # if the stream is finished, yield the chunk and the finish reason
            else:
                # If we're still in thinking mode at the end, close it
                if self.is_thinking:
                    message.content.append(
                        TextPromptMessageContent(data="\n\n</think>")
                    )

                prompt_tokens, completion_tokens = (
                    self._calculate_tokens_from_usage_metadata(chunk.usage_metadata)
                )

                # Fallback to manual calculation if tokens are not available
                if prompt_tokens == 0 or completion_tokens == 0:
                    prompt_tokens = self.get_num_tokens(
                        model=model,
                        credentials=credentials,
                        prompt_messages=prompt_messages,
                    )
                    completion_tokens = self.get_num_tokens(
                        model=model, credentials=credentials, prompt_messages=[message]
                    )
                usage = self._calc_response_usage(
                    model=model,
                    credentials=dict(credentials),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
                yield LLMResultChunk(
                    model=model,
                    prompt_messages=list(prompt_messages),
                    delta=LLMResultChunkDelta(
                        index=index,
                        message=message,
                        finish_reason=candidate.finish_reason,
                        usage=usage,
                    ),
                )

    def _parse_parts(self, parts: Sequence[types.Part] | None, /) -> AssistantPromptMessage:
        """

        Args:
            parts: [
            {
              "video_metadata": null,
              "thought": null,
              "inline_data": null,
              "file_data": null,
              "thought_signature": null,
              "code_execution_result": null,
              "executable_code": null,
              "function_call": null,
              "function_response": null,
              "text": "<|CHUNK|>"
            }
          ]

        Returns:

        """
        contents: list[PromptMessageContent] = []
        function_calls = []

        if not parts:
            return AssistantPromptMessage(
                content=contents,
                tool_calls=function_calls,  # type: ignore
            )

        for part in parts:
            if part.text:
                # Check if we need to start thinking mode
                if part.thought is True and not self.is_thinking:
                    contents.append(TextPromptMessageContent(data="<think>\n\n"))
                    self.is_thinking = True

                # Check if we need to end thinking mode
                elif part.thought is None and self.is_thinking:
                    contents.append(TextPromptMessageContent(data="\n\n</think>"))
                    self.is_thinking = False

                contents.append(TextPromptMessageContent(data=part.text))

            # TODO:
            #  Upstream needs to provide a new type of PromptMessageContent for tracking the code executor's behavior.
            #  executable_code and code_execution_result should not be used as user messages from protocol implementation standards
            if part.executable_code:
                with suppress(Exception):
                    code = part.executable_code.code
                    language = part.executable_code.language.lower()
                    code_block = f"\n```{language}\n{code}\n```\n"
                    contents.append(TextPromptMessageContent(data=code_block))
            if part.code_execution_result:
                with suppress(Exception):
                    result_tpl = f"\n```\n{part.code_execution_result.output}\n```\n"
                    contents.append(TextPromptMessageContent(data=result_tpl))

            # A predicted [FunctionCall] returned from the model that contains a string
            # representing the [FunctionDeclaration.name] with the parameters and their values.
            if part.function_call:
                function_call_part: types.FunctionCall = part.function_call
                # Generate a unique ID since Gemini API doesn't provide one
                function_call_id = (
                    f"gemini_call_{function_call_part.name}_{time.time_ns()}"
                )
                logging.info(f"Generated function call ID: {function_call_id}")
                function_call_name = function_call_part.name
                function_call_args = function_call_part.args
                if not isinstance(function_call_name, str):
                    raise InvokeError("function_call_name received is not a string")
                if not isinstance(function_call_args, dict):
                    raise InvokeError("function_call_args received is not a dict")
                tool_call = AssistantPromptMessage.ToolCall(
                    id=function_call_id,
                    type="function",
                    function=AssistantPromptMessage.ToolCall.ToolCallFunction(
                        name=function_call_name,
                        arguments=json.dumps(function_call_args),
                    ),
                )
                function_calls.append(tool_call)

            # Inlined bytes data
            if part.inline_data:
                inline_data = part.inline_data
                mime_type = inline_data.mime_type
                data = inline_data.data
                if mime_type is None:
                    raise InvokeError("receive inline_data with no mime_type")
                if data is None:
                    raise InvokeError("receive inline_data with no data")
                if mime_type.startswith("image/"):
                    mime_subtype = mime_type.split("/", maxsplit=1)[-1]
                    # Here the data returned by genai-sdk is already a base64-encoded
                    # byte string, so just decode it to utf-8 string is enough.
                    contents.append(
                        ImagePromptMessageContent(
                            format=mime_subtype,
                            base64_data=base64.b64encode(data).decode(),
                            mime_type=mime_type,
                            detail=ImagePromptMessageContent.DETAIL.HIGH,
                        )
                    )
                else:
                    raise InvokeError(f"unsupported mime_type {mime_type}")

        # FIXME: This is a workaround to fix the typing issue in the dify_plugin
        # https://github.com/langgenius/dify-plugin-sdks/issues/41
        # fixed_contents = [content.model_dump(mode="json") for content in contents]
        message = AssistantPromptMessage(
            content=contents,
            tool_calls=function_calls,  # type: ignore
        )
        return message

    def _invoke(
            self,
            model: str,
            credentials: dict,
            prompt_messages: list[PromptMessage],
            model_parameters: dict,
            tools: Optional[list[PromptMessageTool]] = None,
            stop: Optional[list[str]] = None,
            stream: bool = True,
            user: Optional[str] = None,
    ) -> Union[LLMResult, Generator[LLMResultChunk]]:
        """
        Invoke large language model

        :param model: model name
        :param credentials: model credentials
        :param prompt_messages: prompt messages
        :param model_parameters: model parameters
        :param tools: tools for tool calling
        :param stop: stop words
        :param stream: is stream response
        :param user: unique user id
        :return: full response or stream response chunk generator result
        """
        _ = user
        return self._generate(
            model,
            credentials,
            prompt_messages,
            model_parameters,
            tools,
            stop,
            stream,
            user,
        )

    def _generate(
            self,
            model: str,
            credentials: dict,
            prompt_messages: list[PromptMessage],
            model_parameters: Mapping[str, Any],
            tools: Optional[list[PromptMessageTool]] = None,
            stop: Optional[list[str]] = None,
            stream: bool = True,
            user: Optional[str] = None,
    ) -> Union[LLMResult, Generator[LLMResultChunk]]:
        # Validate and adjust feature compatibility
        model_parameters = self._validate_feature_compatibility(model_parameters, tools)

        # == InitConfig == #

        config = types.GenerateContentConfig()
        genai_client = self.get_client(credentials=credentials)

        # == ChatConfig == #

        self._set_chat_parameters(
            config=config, model_parameters=model_parameters, stop=stop
        )

        # Build contents from prompt messages
        file_server_url_prefix = credentials.get("file_url") or None
        contents = self._build_gemini_contents(
            prompt_messages=prompt_messages,
            genai_client=genai_client,
            config=config,
            file_server_url_prefix=file_server_url_prefix,
            model_parameters=model_parameters,
        )

        # == ExplicitCacheConfig == #

        # When enable_explicit_cache is True, cache the system instruction and all
        # messages except the last one so that repeated context is not re-tokenised
        # on every call.  The last user message is kept as the regular "contents".
        if model_parameters.get("enable_explicit_cache", False):
            contents = self._apply_explicit_cache(
                genai_client=genai_client,
                model=model,
                contents=contents,
                config=config,
                model_parameters=model_parameters,
            )

        # == ImageConfig == #

        self._set_image_config(
            config=config, model_parameters=model_parameters, model=model
        )

        # == ThinkingConfig == #

        # To reduce ambiguity, when both configurable parameters are not specified,
        # this configuration should not be explicitly declared.

        # For models that do not support the reasoning mode (such as gemini-2.0-flash),
        # incorrectly setting include_thoughts to True will not cause a system error.

        # When include_thoughts is True, thinking_budget must not be None to obtain valid thinking content.

        # However, setting thinking_budget for models that do not support the thinking mode
        # will result in a 400 INVALID_ARGUMENT error.

        self._set_thinking_config(
            config=config, model_parameters=model_parameters, model_name=model
        )

        # == ResponseModalitiesConfig == #

        # The Gemini part of the model can output mixed-modal responses,
        # e.g. generate images, generate audio.

        self._set_response_modalities(config=config, model_name=model)

        # == ToolUseConfig == #

        # Must be executed after `_validate_feature_compatibility`
        self._set_tool_calling(
            config=config, model_parameters=model_parameters, tools=tools
        )

        # == InvokeModel == #

        # Handle empty contents scenario (e.g., only system instruction provided)
        # Gemini API requires at least one content in the conversation
        if not contents:
            if config.system_instruction:
                # When only system instruction is provided, add it as a user message
                contents = [
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(text=config.system_instruction)]
                    )
                ]
            else:
                raise InvokeBadRequestError(
                    "No valid content to send to Gemini API. "
                    "Please provide at least one user message with content."
                )

        if stream:
            response = genai_client.models.generate_content_stream(
                model=model, contents=contents, config=config
            )
            return self._handle_generate_stream_response(
                model, credentials, response, prompt_messages, genai_client
            )

        response = genai_client.models.generate_content(
            model=model, contents=contents, config=config
        )
        return self._handle_generate_response(
            model, credentials, response, prompt_messages
        )

    def get_client(self, credentials: dict) -> genai.Client:
        """
        Build a genai.Client from credentials.

        Supports three credential formats:
        - 39-char key  → standard Gemini API key
        - 53-char key  → Vertex AI API key
        - >53-char key → base64-encoded service-account JSON (Vertex AI)
        """
        google_api_key = credentials["google_api_key"]
        google_base_url = credentials.get("google_base_url", None) or None

        if len(google_api_key) == 39:
            return genai.Client(
                api_key=google_api_key,
                http_options=types.HttpOptions(base_url=google_base_url),
            )
        elif len(google_api_key) == 53:
            return genai.Client(
                vertexai=True,
                api_key=google_api_key,
                http_options=types.HttpOptions(base_url=google_base_url),
            )
        elif len(google_api_key) > 53:
            service_account_info = json.loads(base64.b64decode(google_api_key))
            project_id = service_account_info.get("project_id")
            location = "global"
            if google_base_url:
                match = re.search(
                    r"https://([a-z0-9-]+)-aiplatform\.googleapis\.com",
                    google_base_url,
                )
                if match:
                    location = match.group(1)
            credential = service_account.Credentials.from_service_account_info(
                service_account_info, scopes=SCOPES
            )
            return genai.Client(
                credentials=credential,
                project=project_id,
                location=location,
                vertexai=True,
                http_options=types.HttpOptions(base_url=google_base_url),
            )
        # Fallback: treat as a plain API key
        return genai.Client(
            api_key=google_api_key,
            http_options=types.HttpOptions(base_url=google_base_url),
        )

    def _count_explicit_cache_tokens(
            self,
            genai_client: genai.Client,
            model: str,
            cacheable_contents: list[types.Content],
            system_instruction: str,
    ) -> int:
        if not cacheable_contents:
            return self._get_num_tokens_by_gpt2(system_instruction)

        count_config = None
        if system_instruction:
            count_config = types.CountTokensConfig(
                system_instruction=system_instruction
            )

        try:
            response = genai_client.models.count_tokens(
                model=model,
                contents=cacheable_contents,
                config=count_config,
            )
            if response.total_tokens is not None:
                return response.total_tokens
        except Exception:
            pass

        text_fragments = [system_instruction] if system_instruction else []
        for content in cacheable_contents:
            for part in content.parts or []:
                if part.text:
                    text_fragments.append(part.text)

        return self._get_num_tokens_by_gpt2("\n".join(text_fragments))

    def _apply_explicit_cache(
            self,
            genai_client: genai.Client,
            model: str,
            contents: list[types.Content],
            config: types.GenerateContentConfig,
            model_parameters: Mapping[str, Any],
    ) -> list[types.Content]:
        """
        Cache system_instruction + static file-attachment text using Gemini
        explicit context caching.

        How it works
        ------------
        The Dify prompt code (main.py) embeds the constant string
        ``===DIFY_CACHE_BOUNDARY===`` inside the user message to mark the
        boundary between stable content (file attachments) and dynamic content
        (RAG retrieval results, web-search snippets, the user's current query).

        This method scans every Content object for a text Part containing that
        marker.  When found it splits that Part in two:

            Before marker → appended to ``cacheable_contents``  (stable, cached)
            After  marker → kept in   ``regular_contents``      (dynamic, sent normally)

        Content objects that do NOT contain the marker are added to
        ``regular_contents`` unchanged (they belong to conversation history or
        are already purely dynamic).

        Result
        ------
        ``cacheable_contents`` (+ ``system_instruction``) → Gemini context cache
        ``regular_contents``                              → generate_content call

        Because the file-attachment text never changes between requests,
        ``cacheable_contents`` is identical on every call → same cache key →
        the same server-side cache entry is reused for the lifetime of the cache.

        No-files fallback
        -----------------
        If the marker is present but the text before it is empty (no file
        attachments), only ``system_instruction`` is cached.  If the total
        cacheable token count is below Gemini's 2 048-token minimum the API
        will raise an error which is caught here and the original ``contents``
        are returned so that normal (uncached) generation proceeds.

        No-marker fallback
        ------------------
        If no Content contains the marker (e.g. the feature is used against a
        workflow that has not been updated to insert the boundary) the method
        returns the original ``contents`` unchanged.
        """
        cache_ttl: int = int(model_parameters.get("cache_ttl", 3600))
        system_instruction: str = config.system_instruction or ""

        # ── Scan contents for the boundary marker ───────────────────────────
        cacheable_contents: list[types.Content] = []
        regular_contents: list[types.Content] = []
        boundary_found = False

        for content in contents:
            if boundary_found:
                # Everything after the boundary-bearing Content is dynamic.
                regular_contents.append(content)
                continue

            parts = content.parts or []
            split_part_idx: int | None = None
            split_text_before: str = ""
            split_text_after: str = ""

            for i, part in enumerate(parts):
                if part.text and _CACHE_BOUNDARY in part.text:
                    before, after = part.text.split(_CACHE_BOUNDARY, 1)
                    split_part_idx = i
                    split_text_before = before.strip()
                    split_text_after = after.strip()
                    boundary_found = True
                    break

            if not boundary_found:
                # No marker in this Content → treat as dynamic (conversation
                # history or purely dynamic user message).
                regular_contents.append(content)
                continue

            # Build the cacheable Content: all parts before the split part,
            # plus the text before the marker (if non-empty).
            cacheable_parts: list[types.Part] = list(parts[:split_part_idx])
            if split_text_before:
                cacheable_parts.append(types.Part.from_text(text=split_text_before))

            if cacheable_parts:
                cacheable_contents.append(
                    types.Content(role=content.role, parts=cacheable_parts)
                )

            # Build the regular Content: text after the marker plus any
            # remaining parts in the same Content object.
            regular_parts: list[types.Part] = []
            if split_text_after:
                regular_parts.append(types.Part.from_text(text=split_text_after))
            regular_parts.extend(parts[split_part_idx + 1:])

            if regular_parts:
                regular_contents.append(
                    types.Content(role=content.role, parts=regular_parts)
                )

        # ── Guard: marker must have been present ─────────────────────────────
        if not boundary_found:
            logging.debug(
                "Explicit cache skipped: _CACHE_BOUNDARY marker not found in "
                "any Content. Update the Dify prompt code (main.py) to insert "
                f"'{_CACHE_BOUNDARY}' between the static and dynamic sections."
            )
            return contents

        # ── Guard: regular side must not be empty ────────────────────────────
        if not regular_contents:
            logging.debug(
                "Explicit cache skipped: no dynamic content after the boundary "
                "marker — nothing to send as the actual request."
            )
            return contents

        # ── Guard: need something to cache ───────────────────────────────────
        if not system_instruction and not cacheable_contents:
            logging.debug(
                "Explicit cache skipped: no system_instruction and no file "
                "content before the boundary marker."
            )
            return contents
        min_explicit_cache_tokens = int(
            model_parameters.get("min_explicit_cache_tokens", 0) or 0
        )
        if min_explicit_cache_tokens > 0:
            cacheable_token_count = self._count_explicit_cache_tokens(
                genai_client=genai_client,
                model=model,
                cacheable_contents=cacheable_contents,
                system_instruction=system_instruction,
            )
            if cacheable_token_count < min_explicit_cache_tokens:
                return contents

        # ── Build a stable cache key ─────────────────────────────────────────
        # Key = model + system_instruction + cacheable file text.
        # This is identical on every call as long as the files don't change.
        try:
            cacheable_repr = str(
                [
                    c.model_dump() if hasattr(c, "model_dump") else repr(c)
                    for c in cacheable_contents
                ]
            )
        except Exception:
            cacheable_repr = repr(cacheable_contents)

        cache_key = f"{model}::{hash(system_instruction)}::{hash(cacheable_repr)}"

        # ── Try to reuse an existing valid cache ─────────────────────────────
        if cache_key in _explicit_cache_registry:
            cached_name, expire_ts = _explicit_cache_registry[cache_key]
            if time.time() < expire_ts - 60:  # 60-second safety margin
                try:
                    genai_client.caches.get(name=cached_name)
                    config.cached_content = cached_name
                    config.system_instruction = None  # already inside the cache
                    logging.debug(f"Reusing explicit cache: {cached_name}")
                    return regular_contents
                except Exception:
                    # Server-side cache gone; fall through to recreate.
                    _explicit_cache_registry.pop(cache_key, None)

        # ── Create a new cache ───────────────────────────────────────────────
        try:
            cache_config_kwargs: dict[str, Any] = {"ttl": f"{cache_ttl}s"}
            if system_instruction:
                cache_config_kwargs["system_instruction"] = system_instruction
            if cacheable_contents:
                cache_config_kwargs["contents"] = cacheable_contents

            cache = genai_client.caches.create(
                model=model,
                config=types.CreateCachedContentConfig(**cache_config_kwargs),
            )
            _explicit_cache_registry[cache_key] = (
                cache.name,
                time.time() + cache_ttl,
            )
            config.cached_content = cache.name
            config.system_instruction = None  # now lives inside the cache
            logging.debug(
                f"Created explicit cache: {cache.name} "
                f"(system_prompt={'yes' if system_instruction else 'no'}, "
                f"cached_turns={len(cacheable_contents)}, "
                f"regular_turns={len(regular_contents)}, "
                f"TTL={cache_ttl}s)"
            )
            return regular_contents

        except Exception as exc:
            logging.warning(
                f"Explicit cache creation failed, falling back to normal "
                f"generation: {exc}"
            )
            return contents

    def get_num_tokens(
            self,
            model: str,
            credentials: dict,
            prompt_messages: list[PromptMessage],
            tools: Optional[list[PromptMessageTool]] = None,
    ) -> int:
        """
        Get number of tokens for given prompt messages

        :param model: model name
        :param credentials: model credentials
        :param prompt_messages: prompt messages
        :param tools: tools for tool calling
        :return:md = genai.GenerativeModel(model)
        """
        prompt = self._convert_messages_to_prompt(prompt_messages)

        # TODO(QIN2DIM): Fix the issue of inaccurate counting of Gemini Tokens
        return self._get_num_tokens_by_gpt2(prompt)

    def validate_credentials(self, model: str, credentials: dict) -> None:
        """
        Validate model credentials using actual LLM generation API
        to ensure credentials work for real usage.

        :param model: model name
        :param credentials: model credentials
        :return:
        """
        try:
            genai_client = self.get_client(credentials=credentials)
            # Use generate_content instead of count_tokens to validate credentials
            # This ensures the credentials can actually be used for LLM generation
            genai_client.models.generate_content(
                model=model,
                contents="ping",
                config=types.GenerateContentConfig(
                    temperature=0,
                    max_output_tokens=20,
                ),
            )
        except Exception as ex:
            raise CredentialsValidateFailedError(str(ex))
