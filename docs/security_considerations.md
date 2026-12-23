# Security Considerations {#ovms_docs_security}

## Security Considerations

By default, the OpenVINO Model Server containers start with the security context of a local account `ovms` with Linux UID 5000. This ensures the Docker container does not have elevated permissions on the host machine. This is in line with best practices to use minimal permissions when running containerized applications. You can change the security context by adding the `--user` parameter to the Docker run command. This may be needed for loading mounted models with restricted access.
For additional security hardening, you might also consider preventing write operations on the container root filesystem by adding a `--read-only` flag. This prevents undesired modification of the container files. In case the cloud storage used for the model repository (S3, Google Storage, or Azure storage) is restricting the root filesystem, it should be combined with `--tmpfs /tmp` flag.

```
docker run --rm -d --user $(id -u):$(id -g) --read-only --tmpfs /tmp -p 9000:9000 openvino/model_server:latest \
--model_path s3://bucket/model --model_name model --port 9000

```
---
OpenVINO Model Server currently does not provide access restrictions and traffic encryption on gRPC and REST API endpoints. The endpoints can be secured using network settings like docker network settings or network firewall on the host. The recommended configuration is to place OpenVINO Model Server behind any reverse proxy component or load balancer, which provides traffic encryption and user authorization.

When deploying in environments where only local access is required, administrators can configure the server to bind exclusively to localhost addresses. This can be achieved by setting the bind address to `127.0.0.1` for IPv4 or `::1` for IPv6, which restricts incoming connections to the local machine only. This configuration prevents external network access to the server endpoints, providing an additional layer of security for local development or testing environments.
```
--grpc_bind_address 127.0.0.1,::1 --rest_bind_address 127.0.0.1,::1
```

See also:
- [Securing OVMS with NGINX](../extras/nginx-mtls-auth/README.md)
- [Securing models with OVSA](https://docs.openvino.ai/2026/about-openvino/openvino-ecosystem/openvino-project/openvino-security-add-on.html)

---
Generative endpoints starting with `/v3` may be restricted with API-key authorization. Configure normal requests with `api_key_file` or `API_KEY`, and optionally configure fast-priority requests with `priority_api_key_file` or `PRIORITY_API_KEY`.

Each file's first line is used as the key. The normal key authorizes normal-priority requests. The priority key authorizes both normal and fast-priority requests. A normal key cannot make a request with `service_tier="fast"`. If neither key is configured, authorization is disabled and no key restriction applies. The client sends the selected key in the `Authorization` header as `Bearer <api_key>`.

Fast-priority requests are currently unavailable because this GenAI build does not support priority scheduling, regardless of the configured key.

OVMS supports multimodal models with image inputs provided as URL. However, to prevent Request Forgery (SSRF) attacks, all the URLs are restricted by default. To allow fetching image from specific domains use `--allowed_media_domains` parameter described [here](parameters.md). Also, consider setting OVMS_MEDIA_URL_ALLOW_REDIRECTS=1 to allow HTTP redirects, by default disabled to prevent from bypassing domain restrictions. 

---

OpenVINO Model Server has a set of mechanisms preventing denial of service attacks from the client applications. They include the following:
- setting the number of inference execution streams which can limit the number of parallel inference calls in progress for each model. It can be tuned with `NUM_STREAMS` or `PERFORMANCE_HINT` plugin config.
- setting the maximum number of gRPC threads which is, by default, configured to the number 8 * number_of_cores. It can be changed with the parameter `--grpc_max_threads`.
- setting the maximum number of REST workers which is, by default, configured to the number 4 * number_of_cores. It can be changed with the parameter `--rest_workers`.
- maximum size of REST and GRPC message which is 1GB - bigger messages will be rejected
- setting max_concurrent_streams which defines how many concurrent threads can be initiated from a single client - the remaining will be queued. The default is equal to the number of CPU cores. It can be changed with the `--grpc_channel_arguments grpc.max_concurrent_streams=8`.
- setting the gRPC memory quota for the requests buffer - the default is 2GB. It can be changed with `--grpc_memory_quota=2147483648`. Value `0` invalidates the quota.
- guarding binary image inputs against decompression amplification. A small compressed image can decode into a much larger raw buffer, and for vision language models it can amplify further inside the vision encoder, so the decoded image size is bounded **by pixel count** both before and after decoding. The following limits apply:
    - `--max_image_decode_pixels` - OVMS's first validation layer and in-process pixel budget (default `67108864`, matching `OPENCV_IO_MAX_IMAGE_PIXELS`) enforced on every request across all images. Images whose header-declared pixel count OVMS can estimate are rejected before decoding when they exceed the limit.
    - `--allow_unestimatable_image_formats` - when `false` (default), images whose decoded pixel count cannot be estimated are rejected; set `true` only if you must accept such formats.
    - `OPENCV_IO_MAX_IMAGE_PIXELS` - OpenCV's second validation layer for unestimatable formats allowed by the setting above. OpenCV applies this header-stage guard during decoding. It is read once when its image-codec library initializes and is **separate** from the CLI parameter above (changing `--max_image_decode_pixels` does not change OpenCV's internal limit). OVMS sets it to `67108864` during server initialization when unset or empty, before loading its optional OpenCV plugins. Explicit values are preserved. Applications embedding OVMS that load OpenCV before starting the server must set it before that earlier load.

  See [input media decode protection](parameters.md#input-media-decode-protection) for details.
  - guarding encoded H.264/AVC MP4 input separately. `--max_encoded_video_file_size_bytes` limits compressed local files and downloaded sources, and [`--max_video_decode_pixels`](parameters.md#input-media-decode-protection) limits the sum of selected decoded-frame pixels in each request. This request-wide pixel ceiling is separate from the per-video `video_max_frames`/`--input_video_max_frames` cap; both must be satisfied, and OVMS rejects a request that exceeds either rather than automatically lowering its frame count. The decoder processes H.264 samples sequentially because selected frames may depend on preceding samples; FPS sampling reduces retained output memory, not decoding work. Requests whose requested FPS exceeds `video_max_frames` are rejected before decoding.
- validating incoming JSON request bodies with a lightweight RapidJSON SAX pre-scan that rejects malformed, overly deep, or overly complex payloads before building a full DOM document. The guard is configurable with `--json_max_complexity` and helps reduce CPU and memory exhaustion risks from adversarial or malformed inputs.

---

- MediaPipe does not validate all the settings during graph initialization. Some settings are checked during graph creation phase (upon request processing). Therefore it is a good practice to always test the configuration by sending example requests to the KServe endpoints before deployment.
