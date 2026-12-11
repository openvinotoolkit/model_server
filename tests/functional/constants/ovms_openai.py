#
# Copyright (c) 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# pylint: disable=arguments-differ

from dataclasses import dataclass
from typing import Union

from tests.functional.utils.inference.serving.openai import (
    OpenAIChatCompletionsRequestParams,
    OpenAICommonCompletionsRequestParams,
    OpenAICommonImagesRequestParams,
    OpenAICompletionsRequestParams,
    OpenAIEmbeddingsRequestParams,
    OpenAIImagesEditsRequestParams,
    OpenAIImagesGenerationsRequestParams,
    OpenAIResponsesRequestParams,
    OpenAIRequestParams,
    OpenAIWrapper,
    OpenAIAudioTranscriptionsRequestParams,
    OpenAIAudioTranslationsRequestParams,
    OpenAIAudioSpeechRequestParams,
)


@dataclass
class MaxTokensValues:
    DEFAULT = 30
    DEFAULT_COMPARE_JINJA = 50
    VLM_COMPARE = 50
    COMPARE = 100
    BASIC_WITH_REASONING = 500
    COMPARE_LONG = 1000
    CACHE_OVERLOAD = 100000
    SHORT = 10
    LONG = 10000
    TOOLS = 2048


class TemperatureValues:
    TEST_DEFAULT = 0
    OVMS_DEFAULT = 1


class EncodingFormatValues:
    FLOAT = "float"
    BASE64 = "base64"

    @classmethod
    def values(cls):
        values = [
            value for key, value in vars(cls).items() if not key.startswith("__") and not isinstance(value, classmethod)
        ]
        return values


class MaxPromptLenValues:
    NPU_DEFAULT = 10240


class ImagesRequestParamsValues:
    N_DEFAULT = 1
    NUM_INFERENCE_STEPS_DEFAULT = 50
    NUM_INFERENCE_STEPS_FLUX = 3
    NUM_INFERENCE_STEPS_SDXL = 25
    NUM_INFERENCE_STEPS_DREAMLIKE_INPAINTING = 100
    NUM_INFERENCE_STEPS_NPU = 1
    RNG_SEED_DEFAULT = 42
    SIZE_DEFAULT = "512x512"
    SIZE_EDITS_DEFAULT = "336x224"
    STRENGTH_DEFAULT = 0.7
    STRENGTH_DEFAULT_NPU = 1.0
    MIXED_NPU_DEVICE = "NPU NPU GPU"


class ResponseFormatValues:
    DEFAULT = {
        "type": "json_schema",
        "json_schema": {
            "description": "city and country sch",
            "schema": {
                "properties": {
                   "city": {
                      "title": "City",
                      "type": "string",
                   },
                   "country": {
                      "title": "Country",
                      "type": "string",
                   },
                },
                "required": ["city", "country"],
                "additionalProperties": False,
            },
            "name": "schema_name",
            "strict": False,
        },
    }


@dataclass
class OvmsCommonRequestParams:

    def prepare_dict_with_extra_body(self, openai_base_classes: list):
        request_params_dict = {"extra_body": {}}
        for key, value in vars(self).items():
            if value is not None:
                if any(key in vars(openai_base_class) for openai_base_class in openai_base_classes):
                    request_params_dict[key] = value
                else:
                    request_params_dict["extra_body"][key] = value
        return request_params_dict


@dataclass
class OvmsCommonCompletionsRequestParams(OpenAICommonCompletionsRequestParams, OvmsCommonRequestParams):
    ignore_eos: bool = None
    skip_special_tokens: bool = None
    length_penalty: float = None
    include_stop_str_in_output: bool = None
    top_k: int = None
    repetition_penalty: float = None
    num_assistant_tokens: int = None
    assistant_confidence_threshold: float = None
    max_ngram_size: int = None

    def set_default_values(self, **kwargs):
        super().set_default_values(**kwargs)
        self.ignore_eos = False
        self.length_penalty = 1.0
        self.repetition_penalty = 1.0


@dataclass
class OvmsChatCompletionsRequestParams(OvmsCommonCompletionsRequestParams, OpenAIChatCompletionsRequestParams):
    # Some request parameters are supported by OVMS but not by OpenAI API. For full list go to:
    # https://github.com/openvinotoolkit/model_server/blob/releases/2026/5.1/docs/model_server_rest_api_chat.md
    best_of: int = None
    tools: list = None
    tool_choice: Union[dict, str] = None
    chat_template_kwargs: dict = None

    def prepare_dict(self, set_null_values=False, use_extra_body=True):
        if use_extra_body:
            return self.prepare_dict_with_extra_body(
                [OpenAICommonCompletionsRequestParams, OpenAIChatCompletionsRequestParams],
            )
        return super().prepare_dict(set_null_values=set_null_values)

    def set_default_values(self, **kwargs):
        super().set_default_values(**kwargs)
        if not self.stream:
            self.best_of = 1


@dataclass
class OvmsCompletionsRequestParams(OvmsCommonCompletionsRequestParams, OpenAICompletionsRequestParams):
    # Some of the request parameters are supported by OVMS but not by OpenAI API. For full list go to:
    # https://github.com/openvinotoolkit/model_server/blob/releases/2026/5.1/docs/model_server_rest_api_completions.md

    def prepare_dict(self, set_null_values=False, use_extra_body=True):
        if use_extra_body:
            return self.prepare_dict_with_extra_body(
                [OpenAICommonCompletionsRequestParams, OpenAICompletionsRequestParams],
            )
        return super().prepare_dict(set_null_values=set_null_values)


@dataclass
class OvmsResponsesRequestParams(OpenAIResponsesRequestParams, OvmsCommonRequestParams):
    stop: Union[str, list] = None
    ignore_eos: bool = None
    skip_special_tokens: bool = None
    include_stop_str_in_output: bool = None
    logprobs: bool = None
    response_format: dict = None
    chat_template_kwargs: dict = None
    n: int = None
    best_of: int = None
    length_penalty: float = None
    top_k: int = None
    repetition_penalty: float = None
    frequency_penalty: float = None
    presence_penalty: float = None
    seed: int = None
    num_assistant_tokens: int = None
    assistant_confidence_threshold: float = None
    max_ngram_size: int = None

    def set_default_values(self, **kwargs):
        super().set_default_values(**kwargs)
        self.ignore_eos = False
        self.stop = ","

    def prepare_dict(self, set_null_values=False, use_extra_body=True):
        if use_extra_body:
            return self.prepare_dict_with_extra_body([OpenAIResponsesRequestParams])
        return super().prepare_dict(set_null_values=set_null_values)


@dataclass
class OvmsCommonImagesRequestParams(OpenAICommonImagesRequestParams, OvmsCommonRequestParams):
    prompt_2: str = None
    prompt_3: str = None
    negative_prompt: str = None
    negative_prompt_2: str = None
    negative_prompt_3: str = None
    num_images_per_prompt: int = None
    num_inference_steps: int = None
    guidance_scale: float = None
    rng_seed: int = None
    max_sequence_length: int = None
    height: int = None
    width: int = None

    def set_default_values(self, **kwargs):
        super().set_default_values(**kwargs)
        self.num_inference_steps = 50
        self.rng_seed = 42


@dataclass
class OvmsImagesGenerationsRequestParams(OvmsCommonImagesRequestParams, OpenAIImagesGenerationsRequestParams):

    def prepare_dict(self, set_null_values=False, use_extra_body=True):
        if use_extra_body:
            return self.prepare_dict_with_extra_body(
                [OpenAICommonImagesRequestParams, OpenAIImagesGenerationsRequestParams],
            )
        return super().prepare_dict(set_null_values=set_null_values)


@dataclass
class OvmsImagesEditsRequestParams(OvmsCommonImagesRequestParams, OpenAIImagesEditsRequestParams):
    strength: float = None

    def prepare_dict(self, set_null_values=False, use_extra_body=True):
        if use_extra_body:
            return self.prepare_dict_with_extra_body(
                [OpenAICommonImagesRequestParams, OpenAIImagesEditsRequestParams],
            )
        return super().prepare_dict(set_null_values=set_null_values)

    def set_default_values(self, **kwargs):
        super().set_default_values(**kwargs)
        self.strength = 0.7


@dataclass
class OvmsEmbeddingsRequestParams(OpenAIEmbeddingsRequestParams):
    pass


@dataclass
class OvmsAudioTranscriptionsRequestParams(OpenAIAudioTranscriptionsRequestParams):
    pass


@dataclass
class OvmsAudioTranslationsRequestParams(OpenAIAudioTranslationsRequestParams):
    pass


@dataclass
class OvmsAudioSpeechRequestParams(OpenAIAudioSpeechRequestParams):
    pass


class OvmsOpenAIRequestParamsBuilder:

    def __init__(self, endpoint, **kwargs):
        self.endpoint = endpoint
        if self.endpoint == OpenAIWrapper.CHAT_COMPLETIONS:
            self.request_params = OvmsChatCompletionsRequestParams(**kwargs)
        elif self.endpoint == OpenAIWrapper.COMPLETIONS:
            self.request_params = OvmsCompletionsRequestParams(**kwargs)
        elif self.endpoint == OpenAIWrapper.RESPONSES:
            # translate chat/completions parameters
            kwargs["max_output_tokens"] = kwargs.pop("max_tokens", None)
            self.request_params = OvmsResponsesRequestParams(**kwargs)
        elif self.endpoint == OpenAIWrapper.EMBEDDINGS:
            self.request_params = OvmsEmbeddingsRequestParams(**kwargs)
        elif self.endpoint == OpenAIWrapper.IMAGES_GENERATIONS:
            self.request_params = OvmsImagesGenerationsRequestParams(**kwargs)
        elif self.endpoint == OpenAIWrapper.IMAGES_EDITS:
            self.request_params = OvmsImagesEditsRequestParams(**kwargs)
        elif self.endpoint == OpenAIWrapper.MODELS_LIST:
            self.request_params = OpenAIRequestParams()     # no request parameters available
        elif self.endpoint == OpenAIWrapper.MODELS_RETRIEVE:
            self.request_params = OpenAIRequestParams()     # no request parameters available
        elif self.endpoint == OpenAIWrapper.AUDIO_TRANSCRIPTIONS:
            self.request_params = OvmsAudioTranscriptionsRequestParams(**kwargs)
        elif self.endpoint == OpenAIWrapper.AUDIO_TRANSLATIONS:
            self.request_params = OvmsAudioTranslationsRequestParams(**kwargs)
        elif self.endpoint == OpenAIWrapper.AUDIO_SPEECH:
            self.request_params = OvmsAudioSpeechRequestParams(**kwargs)
        else:
            raise NotImplementedError
