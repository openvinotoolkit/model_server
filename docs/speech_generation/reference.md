# Text to speech models Serving {#ovms_docs_text_to_speech_reference}

## Text to speech Calculator
Text to speech pipeline consists of one MediaPipe node - T2S Calculator. To serve the speech generation model, it is required to create a MediaPipe graph configuration file that defines the node and its parameters. The graph configuration file is typically named `graph.pbtxt` and is placed in the model directory.
The `graph.pbtxt` file may be created automatically via [export models script](../../demos/common/export_models/) or manually by an administrator.

Calculator has access to HTTP request and parses it to extract the generation parameters:
```cpp
struct HttpPayload {
    std::string uri;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
    std::shared_ptr<rapidjson::Document> parsedJson;
    std::shared_ptr<ClientConnection> client;
    std::shared_ptr<MultiPartParser> multipartParser;
};
```

The input JSON content should be compatible with the [Speech Generation API](../model_server_rest_api_text_to_speech.md).

The input also includes a side packet with a reference to `TTS_NODE_RESOURCES` which is a shared object representing multiple OpenVINO GenAI pipelines built from OpenVINO models loaded into memory just once.

**Every node based on Speech Generation Calculator MUST have exactly that specification of this side packet:**

`input_side_packet: "TTS_NODE_RESOURCES:t2s_servable"`

**If it is missing or modified, model server will fail to provide graph with the model**

The calculator produces `std::string` MediaPipe packets containing WAV or PCM audio. Qwen3 TTS PCM output streaming requires a compatible GenAI build, a stateful codec decoder export, and a loopback-enabled graph.

Let's have a look at the example graph definition:
```protobuf
input_stream: "HTTP_REQUEST_PAYLOAD:input"
output_stream: "HTTP_RESPONSE_PAYLOAD:output"

node {
  name: "T2sExecutor"
  input_side_packet: "TTS_NODE_RESOURCES:t2s_servable"
  calculator: "T2sCalculator"
  input_stream: "LOOPBACK:loopback"
  input_stream: "HTTP_REQUEST_PAYLOAD:input"
  output_stream: "LOOPBACK:loopback"
  output_stream: "HTTP_RESPONSE_PAYLOAD:output"
  input_stream_info: {
    tag_index: "LOOPBACK:0"
    back_edge: true
  }
  node_options: {
    [type.googleapis.com / mediapipe.T2sCalculatorOptions]: {
      models_path: "./",
      target_device: "CPU"
    }
  }
  input_stream_handler {
    input_stream_handler: "SyncSetInputStreamHandler"
    options {
      [mediapipe.SyncSetInputStreamHandlerOptions.ext] {
        sync_set { tag_index: "LOOPBACK:0" }
      }
    }
  }
}
```

Above node configuration should be used as a template since user is not expected to change most of it's content. Actually only `node_options` requires user attention as it specifies OpenVINO GenAI pipeline parameters. The rest of the configuration can remain unchanged.

The calculator supports the following `node_options` for tuning the pipeline configuration:
-    `required string models_path` - location of the models and scheduler directory (can be relative);
-    `optional string target_device` - device to load models to. Supported values: "CPU", "GPU", "NPU". Default value is set to GPU if available on the platform, CPU otherwise.

We recommend using [export script](../../demos/common/export_models/README.md) to prepare models directory structure for serving.
Check [supported models](https://openvinotoolkit.github.io/openvino.genai/docs/supported-models/#speech-generation-models).

### Text to speech calculator limitations
- Supported speech generation models follow OpenVINO GenAI speech generation support, including SpeechT5, Kokoro, and Qwen3 TTS.
- Output streaming is limited to Qwen3 TTS with a compatible GenAI build and PCM output. Existing graphs without loopback support unary requests only.

## References
- [Speech Generation API](../model_server_rest_api_text_to_speech.md)
- [Demos](../../demos/audio/README.md#speech-generation)
