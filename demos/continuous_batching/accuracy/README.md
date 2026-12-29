# Testing LLM and VLM serving accuracy {#ovms_demos_continuous_batching_accuracy}

This guide shows how to access to LLM and VLM model over serving endpoint. 

The [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) framework provides a convenient method of evaluating the quality of the model exposed over OpenAI API.
It reports end to end quality of served model from the client application point of view. 

**Note**: Below steps have been verified on Linux

## Preparing the lm-evaluation-harness framework 

Install the framework via pip:
```text
pip3 install --extra-index-url "https://download.pytorch.org/whl/cpu" lm_eval[api] langdetect immutabledict dotenv openai
```

## Starting the model server


Example of LLM and VLM models deployment is documented in other demos like
[Agentic usage for LLM models](../agentic_ai/README.md) 
[Using VLM models](../vlm/README.md)


## Running the tests for LLM models

```text
lm-eval --model local-chat-completions --tasks gsm8k --model_args model=meta-llama/Meta-Llama-3.1-8B-Instruct,base_url=http://localhost:8000/v1/chat/completions,num_concurrent=1,max_retries=3,tokenized_requests=False --verbosity DEBUG  --log_samples --output_path test/ --seed 1 --apply_chat_template --limit 100

local-chat-completions ({'model': 'meta-llama/Meta-Llama-3.1-8B-Instruct', 'base_url': 'http://localhost:8000/v1/chat/completions', 'num_concurrent': 10, 'max_retries': 3, 'tokenized_requests': False}), gen_kwargs: ({}), limit: 100.0, num_fewshot: None, batch_size: 1
|Tasks|Version|     Filter     |n-shot|  Metric   |   |Value|   |Stderr|
|-----|------:|----------------|-----:|-----------|---|----:|---|-----:|
|gsm8k|      3|flexible-extract|     5|exact_match|↑  | 0.62|±  |0.0488|
|     |       |strict-match    |     5|exact_match|↑  | 0.17|±  |0.0378|
```

While testing the non chat model and `completion` endpoint, the command would look like this:

```text
lm-eval --model local-completions --tasks gsm8k --model_args model=meta-llama/Meta-Llama-3.1-8B,base_url=http://localhost:8000/v1/completions,num_concurrent=1,max_retries=3,tokenized_requests=False --verbosity DEBUG  --log_samples --output_path results/ --seed 1 --limit 100

local-completions ({'model': 'meta-llama/Meta-Llama-3.1-8B', 'base_url': 'http://localhost:8000/v1/completions', 'num_concurrent': 10, 'max_retries': 3, 'tokenized_requests': False}), gen_kwargs: ({}), limit: 100.0, num_fewshot: None, batch_size: 1
|Tasks|Version|     Filter     |n-shot|  Metric   |   |Value|   |Stderr|
|-----|------:|----------------|-----:|-----------|---|----:|---|-----:|
|gsm8k|      3|flexible-extract|     5|exact_match|↑  | 0.43|±  |0.0498|
|     |       |strict-match    |     5|exact_match|↑  | 0.43|±  |0.0498|
```

Other examples are below:

```text
lm-eval --model local-chat-completions --tasks leaderboard_ifeval --model_args model=meta-llama/Meta-Llama-3.1-8B-Instruct,base_url=http://localhost:8000/v1/chat/completions,num_concurrent=10,max_retries=3,tokenized_requests=False --verbosity DEBUG --log_samples --output_path test/ --seed 1 --limit 100 --apply_chat_template  
```

```text
lm-eval --model local-completions --tasks wikitext --model_args model=meta-llama/Meta-Llama-3.1-8B,base_url=http://localhost:8000/v1/completions,num_concurrent=10,max_retries=3,tokenized_requests=False --verbosity DEBUG --log_samples --output_path test/ --seed 1 --limit 100
```

## Running the tests for VLM models

Use [lmms-eval project](https://github.com/EvolvingLMMs-Lab/lmms-eval) - mme and mmmu_val tasks. 

```text
export OPENAI_BASE_URL=http://localhost:8000/v1
export OPENAI_API_KEY="unused"
git clone https://github.com/EvolvingLMMs-Lab/lmms-eval
cd lmms-eval
pip install -e . --extra-index-url "https://download.pytorch.org/whl/cpu"
python -m lmms_eval \
    --model openai_compatible \
    --model_args model_version=OpenVINO/InternVL2-8B_int4-ov,max_retries=1 \
    --tasks mme,mmmu_val \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix openai_compatible \
    --output_path ./logs
```

**Results example:**

```text
openai_compatible (model_version=OpenGVLab/InternVL2_5-8B,max_retries=1), gen_kwargs: (), limit: None, num_fewshot: None, batch_size: 1
| Tasks  |Version|Filter|n-shot|       Metric       |   |  Value  |   |Stderr|
|--------|-------|------|-----:|--------------------|---|--------:|---|------|
|mme     |Yaml   |none  |     0|mme_cognition_score |↑  | 600.3571|±  |   N/A|
|mme     |Yaml   |none  |     0|mme_perception_score|↑  |1618.2984|±  |   N/A|
|mmmu_val|      0|none  |     0|mmmu_acc            |↑  |   0.5322|±  |   N/A|

```


## Running the tests for agentic models with function calls

Use [Berkeley function call leaderboard ](https://github.com/ShishirPatil/gorilla/tree/main/berkeley-function-call-leaderboard)


```text
git clone https://github.com/ShishirPatil/gorilla
cd gorilla/berkeley-function-call-leaderboard
git checkout 9b8a5202544f49a846aced185a340361231ef3e1
curl -s https://raw.githubusercontent.com/openvinotoolkit/model_server/refs/heads/main/demos/continuous_batching/accuracy/gorilla.patch | git apply -v
pip install -e . --extra-index-url "https://download.pytorch.org/whl/cpu"
```
The commands below assumes the models is deployed with the name `ovms-model`. It must match the name set in the `bfcl_eval/constants/model_config.py`.
```text
export OPENAI_BASE_URL=http://localhost:8000/v1
export CHAT_TEMPLATE_KWARGS='{"enable_thinking":false, "reasoning_effort":"low", "preserve_reasoning":false}'

bfcl generate --model ovms-model --test-category simple_python,multiple,multi_turn_base --temperature 0.0 --num-threads 10 -o --result-dir model_name_dir
bfcl evaluate --model ovms-model --result-dir model_name_dir 
```

Alternatively, use the model name `ovms-model-stream` to run the tests with stream requests. The results should be the same.
```text
export OPENAI_BASE_URL=http://localhost:8000/v1
bfcl generate --model ovms-model-stream --test-category simple_python,multiple,multi_turn_base --temperature 0.0 --num-threads 10 -o --result-dir model_name_dir
bfcl evaluate --model ovms-model-stream --result-dir model_name_dir 
```

**Analyzing results**
The output artifacts will be stored in `result` and `scores`. For example:

```text
cat score/openvino-qwen3-8b-int4-FC/BFCL_v4_simple_python_score.json | head -1
{"accuracy": 0.95, "correct_count": 380, "total_count": 400}
```
Those results can be compared with the reference from the [berkeley leaderbaord](https://gorilla.cs.berkeley.edu/leaderboard.html#leaderboard).


## Running Terminal-Bench 2.1 leaderboard tasks

Terminal-Bench tasks run in Docker containers using the [Harbor](https://github.com/harbor-framework/harbor) harness. Install Docker and [uv](https://docs.astral.sh/uv/), then install Harbor in the Python environment used for evaluation:

```text
pip install harbor
```

Start OVMS with the model available through its OpenAI-compatible chat completions API. The endpoint must be reachable from Harbor task containers. Use `localhost` only when the container can reach OVMS there; otherwise set `OPENAI_BASE_URL` to a host name or address reachable from the container.

```text
export OPENAI_BASE_URL=http://localhost:8000/v1
export OPENAI_API_KEY=unused
export OVMS_MODEL=Qwen/Qwen3.6-35B-A3B
```

Run the complete 2.1 dataset with five samples per task, as required by the leaderboard evaluation instructions. See the [Terminal-Bench 2.1 leaderboard repository](https://github.com/harbor-framework/terminal-bench-2-1) for current submission status and instructions.

```text
harbor run \
    --dataset terminal-bench/terminal-bench-2-1 \
    --agent terminus-2 \
    --model "openai/${OVMS_MODEL}" \
    --effort none \
    --agent-kwarg 'llm_call_kwargs={"max_completion_tokens":4048}' \
    --agent-timeout-multiplier 2 \
    --agent-env "OPENAI_BASE_URL=${OPENAI_BASE_URL}" \
    --agent-env "OPENAI_API_KEY=${OPENAI_API_KEY}" \
    --allow-environment-host localhost \
    --n-samples 5 \
    --n-concurrent 1
```

The `--dataset` command above resolves the benchmark through Harbor's dataset registry and does not require cloning the repository. For a one-task smoke test that also runs the verifier, clone the dataset locally and pass the task directory with `--path`; this avoids the remote dataset lookup. `regex-log` below passed once with the settings shown.

```text
git clone --depth 1 https://github.com/harbor-framework/terminal-bench-2-1.git /tmp/terminal-bench-2-1

harbor run \
    --path /tmp/terminal-bench-2-1/tasks/regex-log \
    --agent terminus-2 \
    --model "openai/${OVMS_MODEL}" \
    --effort none \
    --agent-kwarg 'llm_call_kwargs={"max_completion_tokens":4048}' \
    --agent-timeout-multiplier 2 \
    --agent-env "OPENAI_BASE_URL=${OPENAI_BASE_URL}" \
    --agent-env "OPENAI_API_KEY=${OPENAI_API_KEY}" \
    --allow-environment-host localhost \
    --n-samples 1 \
    --n-concurrent 1 \
    --enable-verification
```

Viewing results from the browser:

```text
harbor view --port 8080 --host 0.0.0.0 ./jobs

```
