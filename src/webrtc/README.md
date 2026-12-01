# WebRTC audio transport

These are internal transport components for a future realtime API; they do not
add an endpoint or enable WebRTC in the server binary.

To build and run the transport tests in a Linux OVMS build container:

```bash
bazel test --define BUILD_WITH_WEBRTC=1 --test_output=errors \
  //src/webrtc:audio_utterance_buffer_test \
  //src/webrtc:opus_audio_codec_test \
  //src/webrtc:webrtc_peer_connection_test
```

The Opus and peer-connection targets are opt-in and incompatible with Windows.
