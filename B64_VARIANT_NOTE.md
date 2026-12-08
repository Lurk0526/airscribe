# airscribe-b64 variant (prepared 2026-12-06, not yet deployed)

Why: the GitHub MCP connector only accepts UTF-8 text files — `push_files`
rejects binary/non-UTF-8 content and `create_or_update_file` takes a string
it base64-encodes itself, so the binary `model/emnist_cnn.onnx` (18 KB) +
`model/emnist_cnn.onnx.data` (386 KB) cannot be pushed through it. Vercel
would need the user's one-tap authorization instead.

What changed vs `../airscribe` (identical otherwise):
- `model/emnist_cnn.onnx` + `model/emnist_cnn.onnx.data` replaced by
  `model/emnist_cnn.b64`: base64 text of a single-file ONNX model made by
  inlining the external weights (`onnx.save_model(..., save_as_external_data=False)`).
- `app.js` `loadModel()` now fetches the `.b64`, decodes it with `atob`, and
  passes the bytes to `ort.InferenceSession.create` (Uint8Array input).

Verified 2026-12-06 (Python onnxruntime, CPU):
- Single-file model: 412,167 bytes; same dummy-input output as the original
  split model (shape (1, 47), max diff 0.0, same top class).
- Base64 round-trip decodes byte-identical to the single-file model.
- All files in this tree are valid UTF-8 (fits `push_files`).

NOT yet verified: in-browser run (needs a real browser to load ORT Web WASM
+ the decoded bytes). Delivery must load the deployed Pages URL and confirm
the "AI model loaded" status + one canvas recognition before submitting to
Devpost. If the browser check fails, fall back to Vercel (user one-tap auth).
