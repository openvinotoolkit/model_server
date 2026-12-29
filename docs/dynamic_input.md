# Dynamic Input in KServe API {#ovms_docs_dynamic_input}

OpenVINO Model Server can serve models with native OpenVINO dynamic shapes. Requests can have different batch sizes or other dimensions, provided their shapes satisfy the model's fixed dimensions and any configured bounds. This avoids reshaping and reloading the model for each request.

## Configure Dynamic Shapes

OVMS inherits dynamic dimensions from a model exported with them. Alternatively, set `--shape` when starting the server, if the model supports reshaping to the requested dimensions. For example, for an NCHW input:

- `--shape "(1,3,-1,-1)"` allows dynamic height and width, with batch size 1 and three channels.
- `--shape "(1,3,200:500,200:500)"` limits both height and width to the range 200 through 500.
- `--shape "(-1,3,224,224)"` allows a dynamic batch dimension with fixed image dimensions.

Dynamic dimensions can be used in other positions as supported by the model. Not all models and operations support dynamic shapes; see the [OpenVINO shape inference documentation](https://docs.openvino.ai/2026/openvino-workflow/running-inference/model-input-output/changing-input-shape.html) and [batch, shape, and layout configuration](shape_batch_size_and_layout.md).

This feature is distinct from [encoded image input](binary_input.md): OVMS can decode and, under certain shape and layout conditions, resize images to a model's input size. That does not make the model input shape dynamic.

## Example: Dynamic Image Dimensions

This example serves the [face-detection-retail-0004 model](https://github.com/openvinotoolkit/open_model_zoo/blob/releases/2021/4/models/intel/face-detection-retail-0004/README.md) with dynamic height and width. The client resizes images to the requested dimensions, sends numeric tensors, and saves images with predicted bounding boxes.

Clone the repository and download the model:

```bash
git clone https://github.com/openvinotoolkit/model_server.git
cd model_server
mkdir -p models/face_detection/1
curl -L https://storage.openvinotoolkit.org/repositories/open_model_zoo/2022.1/models_bin/3/face-detection-retail-0004/FP32/face-detection-retail-0004.bin -o models/face_detection/1/face-detection-retail-0004.bin
curl -L https://storage.openvinotoolkit.org/repositories/open_model_zoo/2022.1/models_bin/3/face-detection-retail-0004/FP32/face-detection-retail-0004.xml -o models/face_detection/1/face-detection-retail-0004.xml
```

On Windows:

```bat
git clone https://github.com/openvinotoolkit/model_server.git
cd model_server
mkdir models\face_detection\1
curl -L https://storage.openvinotoolkit.org/repositories/open_model_zoo/2022.1/models_bin/3/face-detection-retail-0004/FP32/face-detection-retail-0004.bin -o models/face_detection/1/face-detection-retail-0004.bin
curl -L https://storage.openvinotoolkit.org/repositories/open_model_zoo/2022.1/models_bin/3/face-detection-retail-0004/FP32/face-detection-retail-0004.xml -o models/face_detection/1/face-detection-retail-0004.xml
```

Start the server with dynamic height and width:

```bash
docker pull openvino/model_server:latest
docker run --rm -d -v "$(pwd)/models:/models" -p 9000:9000 \
	openvino/model_server:latest --model_name face-detection \
	--model_path /models/face_detection --shape "(1,3,-1,-1)" --port 9000 --target_device CPU
```

On Windows:

```bat
ovms --model_name face-detection --model_path models/face_detection --shape "(1,3,-1,-1)" --port 9000 --target_device CPU
```

Run the [face detection client](../demos/face_detection/python/face_detection.py) with two different input sizes:

```bash
cd demos/face_detection/python
pip install -r ../../common/python/requirements.txt
mkdir results_500x500 results_600x400
python face_detection.py --grpc_port 9000 --width 500 --height 500 --input_images_dir ../../common/static/images/people --output_dir results_500x500
python face_detection.py --grpc_port 9000 --width 600 --height 400 --input_images_dir ../../common/static/images/people --output_dir results_600x400
```

On Windows, open a separate command prompt in the `model_server` directory:

```bat
cd demos\face_detection\python
pip install -r ../../common/python/requirements.txt
mkdir results_500x500
mkdir results_600x400
python face_detection.py --grpc_port 9000 --width 500 --height 500 --input_images_dir ../../common/static/images/people --output_dir results_500x500
python face_detection.py --grpc_port 9000 --width 600 --height 400 --input_images_dir ../../common/static/images/people --output_dir results_600x400
```

The client saves the results in the specified output directories.

## MediaPipe Graphs

For a [MediaPipe graph](mediapipe.md), the graph input tag determines how OVMS converts the KServe request into a packet. Whether different shapes can be processed also depends on the calculators and models downstream. Examples include:

- `OVTENSOR` or an untagged graph input produces an `ov::Tensor`, which can be passed to an `OpenVINOInferenceCalculator` running a model that supports the requested shape.
- `IMAGE` produces a MediaPipe `ImageFrame` from raw HWC pixel data, subject to supported datatypes and channel counts. It does not automatically decode an encoded image file.
- `REQUEST` passes the KServe request to the graph; the receiving calculator must interpret its contents and handle varying inputs.
- `OVMS_PY_TENSOR` converts request inputs to Python tensors for a `PythonExecutorCalculator`. The Python [execute function](./python_support/reference.md#ovmspythonmodel-class) determines how to handle their shapes.

See [MediaPipe graph input types](./mediapipe.md#supported-graph-inputoutput-streams-packet-types) and [Python graph inputs](./python_support/reference.md) for details.

