# OpenAI API embeddings endpoint {#ovms_docs_rest_api_embeddings}

## API Reference
OpenVINO Model Server includes now the `embeddings` endpoint using OpenAI API.
Please see the [OpenAI API Reference](https://platform.openai.com/docs/api-reference/embeddings) for more information on the API.
The endpoint is exposed via a path:

<b>http://server_name:port/v1/embeddings</b>

### Example request

```
curl http://localhost:8000/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "gte-large",
    "input": ["This is a test"],
    "encoding_format": "float"
  }'
```

### Example response

```json
{
  "object": "list",
  "data": [
    {
      "object": "embedding",
      "embedding": [
        -0.03440694510936737,
        -0.02553200162947178,
        -0.010130723007023335,
        -0.013917984440922737,
...
        0.02722850814461708,
        -0.017527244985103607,
        -0.0053995149210095406
      ],
      "index": 0
    }
  ],
  "model": "gte-large",
  "usage":{"prompt_tokens":6,"total_tokens":6}
}
```


### Request

#### Generic

| Param | OpenVINO Model Server | OpenAI /embeddings API | Type | Description |
|-----|----------|----------|---------|-----|
| model | ✅ | ✅ | string (required) | Name of the model to use. Name assigned to a MediaPipe graph configured to schedule generation using desired embedding model.  |
| input | ✅ | ✅ | string/list of strings (required) | Input text to embed, encoded as a string or a list of strings  |
| encoding_format | ✅ | ✅ | float or base64 (default: `float`) | The format to return the embeddings in |
| dimensions | ✅ | ✅ | integer (optional) | Return the first `dimensions` values of each embedding and L2-normalize the result. Accepts values from 1 through the model's output size. Omit to use the model's full output and configured normalization. Use a Matryoshka-trained model to preserve embedding quality when shortening vectors. |

If the graph sets `normalize_embeddings: false`, requests that specify `dimensions` still apply L2 normalization. Requests that omit `dimensions` follow the graph's normalization setting. The server logs a warning when it initializes an embeddings node with `normalize_embeddings: false`.

#### Unsupported params from OpenAI service:
- user

## Response

| Param | OpenVINO Model Server | OpenAI /embeddings API | Type | Description |
|-----|----------|----------|---------|-----|
| data | ✅ | ✅ | array | A list of responses for each string |
| data.embedding | ✅ | ✅ | array of float or base64 string | Vector of embeddings for a string. |
| data.index | ✅ | ✅ | integer | Response index |
| model | ✅ | ✅ | string |  Model name |
| usage | ✅ | ✅ | dictionary |  Info about assessed tokens |

## Error handling
Endpoint can raise an error related to incorrect request in the following conditions:
- Incorrect format of any of the fields based on the schema
- `dimensions` exceeds the model's embedding output size
- Any tokenized input text exceeds the maximum length of the model context. Make sure input documents are chunked to fit the model
- The request body exceeds 2,000,000 bytes
- The number of input documents exceeds `max_batch_size` (default 1024). Set `max_batch_size` in the embeddings graph node options or pass `--max_batch_size` when generating a graph with `--task embeddings`.
- The input tensors exceed 1 GiB. For string batches, the server checks the worst-case padded tensor size (batch size times the model context length) before tokenization, so even short strings may be rejected in a sufficiently large batch. Split such batches into smaller requests.


## References

[End to end demo with embeddings endpoint](../demos/embeddings/README.md)

[Code snippets](./clients_genai.md)
