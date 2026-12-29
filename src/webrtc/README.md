# WebRTC audio transport

These are internal transport components for a future realtime API. They do not
add HTTP endpoints or enable WebRTC in the server.

On Linux, `--define BUILD_WITH_WEBRTC=1` builds the optional
`libovms_webrtc.so` runtime and includes it in `ovms_optional_plugins`. For
Docker builds, pass the same define in `debug_bazel_flags` to include it in
the build stage used for packaging.
Default builds do not include the runtime. The transport and its Opus and
libdatachannel dependencies are linked into this library, not the server.
The loader uses a versioned C interface with opaque handles and loads the
library during serving startup from the OVMS package directories. If loading
fails, startup continues with a warning. Server code obtains the interface from
`Server::getWebRtcRuntimeApi()`, which is null when the runtime is unavailable;
no endpoint behavior is implemented here.
A loaded library remains resident for the process lifetime. Its diagnostics,
including libdatachannel's, are forwarded to the server's `webrtc` logger and
follow the server log level and sinks.

To build and run the transport tests in a Linux OVMS build container:

```text
bazel test --define BUILD_WITH_WEBRTC=1 --test_output=errors \
  //src/webrtc:audio_utterance_buffer_test \
  //src/webrtc:opus_audio_codec_test \
  //src/webrtc:webrtc_peer_connection_test \
  //src/webrtc:webrtc_runtime_loader_test
```

The runtime, Opus and peer-connection targets are opt-in and incompatible with
Windows. A later integration must link the loader, manage peer lifetimes, and
define the HTTP behavior when the runtime is unavailable.
