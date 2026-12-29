## Deploying Model Server in Docker Container {#ovms_docs_deploying_server_docker}

This is a step-by-step guide on how to deploy OpenVINO&trade; Model Server on Linux, using Docker.

**Before you start, make sure you have:**

- [Docker Engine](https://docs.docker.com/engine/) installed
- Intel® Core™ processor or Intel® Xeon® processor
- Linux, macOS or Windows via [WSL](https://docs.microsoft.com/en-us/windows/wsl/)
- (optional) AI accelerators [supported by OpenVINO](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes.html). Accelerators are tested only on bare-metal Linux hosts.

### Launch Model Server Container

This example shows how to launch the model server with a ResNet50 image classification model from a cloud storage:

#### Step 1. Pull Model Server Image

Pull an image from Docker:

```bash
docker pull openvino/model_server:latest
```

or [RedHat Ecosystem Catalog](https://catalog.redhat.com/software/containers/intel/openvino-model-server/607833052937385fc98515de):

```
docker pull registry.connect.redhat.com/intel/openvino-model-server:latest
```

> **NOTE**: You can also pull public image `openvino/model_server:weekly` with development version of the model server, which is built from the main branch. It allow you to evaluate the latest features ahead of official releases.

##### Optional: Compose a Custom OVMS Image

To create a smaller image from an existing OVMS image, see [Composing a Custom Model Server Image](image_composer.md).

#### Step 2. Prepare Data for Serving

##### 2.1 Start the container with the model

```bash
mkdir -p ${HOME}/models/resnet50
curl -L https://huggingface.co/OpenVINO/resnet50-int8-ov/resolve/main/resnet50.bin -o ${HOME}/models/resnet50/resnet50.bin
curl -L https://huggingface.co/OpenVINO/resnet50-int8-ov/resolve/main/resnet50.xml -o ${HOME}/models/resnet50/resnet50.xml
docker run -u $(id -u) -v ${HOME}/models/resnet50:/models -p 9000:9000 openvino/model_server:latest \
--model_name resnet --model_path /models/resnet50.xml --batch_size 1 \
--mean "[123.675,116.28,103.53]" --scale "[58.395,57.12,57.375]" --layout "NHWC:NCHW" --color_format "RGB:BGR" --port 9000
```

##### 2.2 Download input files: an image and a label mapping file

```bash
wget https://raw.githubusercontent.com/openvinotoolkit/model_server/main/demos/common/static/images/zebra.jpeg
wget https://raw.githubusercontent.com/openvinotoolkit/model_server/main/demos/common/python/classes.py
```

##### 2.3 Install the Python-based client package

```bash
pip3 install tritonclient[grpc] numpy
```


#### Step 3. Run Prediction


```bash
echo 'import numpy as np
from classes import imagenet_classes
import tritonclient.grpc as grpcclient

client = grpcclient.InferenceServerClient(url="localhost:9000")

# Get model metadata to discover input/output names
metadata = client.get_model_metadata("resnet")
input_name = metadata.inputs[0].name
output_name = metadata.outputs[0].name

# Load image as binary
with open("zebra.jpeg", "rb") as f:
    img_bytes = f.read()

# Run inference
infer_input = grpcclient.InferInput(input_name, [1], "BYTES")
infer_input.set_data_from_numpy(np.array([img_bytes], dtype=np.object_))
result = client.infer("resnet", [infer_input])
output = result.as_numpy(output_name)
result_index = np.argmax(output[0])
print(imagenet_classes[result_index])' >> predict.py

python predict.py
zebra
```
If everything is set up correctly, you will see 'zebra' prediction in the output.
