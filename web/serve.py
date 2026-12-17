"""Static server for the demo with the cross-origin-isolation headers that let
onnxruntime-web use multi-threaded WASM.  usage: python web/serve.py [port]"""
import functools, http.server, sys
from pathlib import Path


class H(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map,
                      ".mjs": "text/javascript", ".js": "text/javascript", ".wasm": "application/wasm",
                      ".onnx": "application/octet-stream"}

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "credentialless")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


port = int(sys.argv[1]) if len(sys.argv) > 1 else 8791
http.server.ThreadingHTTPServer(("127.0.0.1", port),
                                functools.partial(H, directory=str(Path(__file__).parent))).serve_forever()
