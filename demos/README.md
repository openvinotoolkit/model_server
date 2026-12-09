# Demos {#ovms_docs_demos}

```{toctree}
---
maxdepth: 1
hidden:
---

Text generation <ovms_text_generation>
Image generation <ovms_demos_image_generation>
Audio <ovms_demos_audio>
Omni <ovms_demos_omni>
Text Embeddings <ovms_demos_embeddings>
Text Reranking <ovms_demos_rerank>
Classic models <ovms_demos_classic_models>
MediaPipe <ovms_demos_mediapipe>
Python Node <ovms_demos_python_node>
Integrations <ovms_demos_integrations>
```

## Text Generation
| Demo | Description |
|---|---|
|[LLM Text Generation](continuous_batching/README.md)|Generate text with LLM models and continuous batching pipeline.|
|[VLM Text Generation](continuous_batching/vlm/README.md)|Generate text with VLM models and continuous batching pipeline.|
|[AI Agents with MCP servers](./continuous_batching/agentic_ai/README.md)|OpenAI agents with MCP servers and serving LLM models.|
|[RAG with OpenAI API endpoint and langchain](continuous_batching/rag/README.md)|Example how to use RAG with model server endpoints.|
|[Long context LLMs](./continuous_batching/long_context/README.md)|Recommendations for handling very long context in LLM models.|
|[Structured output](./continuous_batching/structured_output/README.md)|Generate structured (JSON) output from LLM models.|
|[Speculative decoding](./continuous_batching/speculative_decoding/README.md)|Speed up LLM inference with speculative decoding.|
|[LLM on NPU](./llm_npu/README.md)|Generate text with LLM models and NPU acceleration.|
|[VLM on NPU](./vlm_npu/README.md)|Generate text with VLM models and NPU acceleration.|
|[Scaling on multi CPU and GPU](./continuous_batching/scaling/README.md)|Scale LLM serving across multiple CPUs and GPUs.|
|[Loading models in GGUF](gguf/README.md)|Serve GGUF models with OVMS.|
|[Offloading MOE experts to disk](continuous_batching/offload_moe/README.md)|Use LLM MOE models with restricted VRAM by offloading experts to disk.|


## Image Generation
| Demo | Description |
|---|---|
|[Image Generation](image_generation/README.md)|Generate images with diffusion models.|

## Audio
| Demo | Description |
|---|---|
|[Audio demos](audio/README.md)|Text-to-speech and automatic speech recognition demos.|

## Omni
| Demo | Description |
|---|---|
|[Omni demos](omni/README.md)|Multimodal text, image, and audio input with text and speech output.|

## Text Embeddings
| Demo | Description |
|---|---|
|[OpenAI API text embeddings](embeddings/README.md)|Get text embeddings via endpoint compatible with OpenAI API.|

## Text Reranking
| Demo | Description |
|---|---|
|[Reranking with Cohere API](rerank/README.md)|Rerank documents via endpoint compatible with Cohere.|

## Classic Models
| Demo | Description |
|---|---|
|[Image Classification](image_classification/python/README.md)|Run prediction on a JPEG image using image classification model via gRPC API.|
|[Using TensorFlow Model](image_classification_using_tf_model/python/README.md)|Run image classification using directly imported TensorFlow model.|
|[Classification with PaddlePaddle](classification_using_paddlepaddle_model/python/README.md)|Perform classification on an image with a PaddlePaddle model.|
|[Age gender recognition](age_gender_recognition/python/README.md)|Run prediction on a JPEG image using age gender recognition model via gRPC API.|
|[Face Detection](face_detection/python/README.md)|Run prediction on a JPEG image using face detection model via gRPC API.|
|[Person, Vehicle, Bike Detection](person_vehicle_bike_detection/python/README.md)|Run prediction on a video file or camera stream using person, vehicle, bike detection model via gRPC API.|
|[Using input strings](universal-sentence-encoder/README.md)|Handling AI model with text as the model input.|
|[Using output strings](image_classification_with_string_output/README.md)|Handling AI model with string output.|
|[Natural Language Processing with BERT](bert_question_answering/python/README.md)|Provide a knowledge source and a query and use BERT model for question answering via gRPC API. This demo uses dynamic shape feature.|
|[Benchmark Clients](benchmark/README.md)|Generate traffic and measure performance of models served in OpenVINO Model Server.|

## MediaPipe
| Demo | Description |
|---|---|
|[Realtime Stream Analysis](real_time_stream_analysis/python/README.md)|Analyze RTSP video stream in real time with generic application template for custom pre and post processing routines.|
|[Image classification](./mediapipe/image_classification/README.md)|Basic example with a single inference node.|
|[Chain of models](./mediapipe/multi_model_graph/README.md)|A chain of models in a graph.|
|[CLIP image classification](python_demos/clip_image_classification/README.md)|Classify image according to provided labels using CLIP model embedded in a multi-node MediaPipe graph.|
|[ByteTrack (preview)](./mediapipe/bytetrack/README.md)|Detect and track objects from a video source with YOLOX and ByteTrack.|

## Python Node
| Demo | Description |
|---|---|
|[OpenClip with python execution](./python_demos/clip_image_classification/README.md)|A pipeline implementing OpenClip classification in Python Node.|

## Integrations
| Demo | Description |
|---|---|
|[Integration with Open WebUI](integration_with_OpenWebUI/README.md)|Using Open WebUI with OVMS as inference provider. Shows text and image generation as well as usage with RAG and tools.|
|[Integration with OpenHands](integration_with_OpenHands/README.md)|Use OpenHands as a software engineering agent with OVMS as the local inference provider.|
|[Visual Studio Code assistant](./code_local_assistant/README.md)|Use Continue extension in Visual Studio Code with local OVMS serving.|
|[Cline coding agent integration](./cline_integration/README.md)|Use the Cline coding agent in Visual Studio Code with local OVMS serving, including MCP, image input and reasoning_effort usage.|
|[Integration with DeepAgents Code](integration_with_deepagents_code/README.md)|Using DeepAgents Code with OVMS as inference provider. Shows MCP server creation, subagent-based validation and tool use.|
|[GitHub Copilot integration](./copilot_integration/README.md)|Use GitHub Copilot in Visual Studio Code with local OVMS serving via a custom endpoint model.|

