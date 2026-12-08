import functools
import json
import os
import socket
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
TAGS_PATH = os.path.join(WEB_DIR, "data", "location_tags.json")

if not os.path.exists(TAGS_PATH):
    with open(TAGS_PATH, "w", encoding="utf-8") as f:
        json.dump({}, f, indent=2)


class ArcadiaHandler(SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path == "/api/save-tags":
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            try:
                data = json.loads(body.decode("utf-8"))
                with open(TAGS_PATH, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                resp = json.dumps({"ok": True, "count": len(data)}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
            except Exception as e:
                resp = json.dumps({"ok": False, "error": str(e)}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
        else:
            self.send_error(404)


class DualStackServer(ThreadingHTTPServer):
    address_family = socket.AF_INET6
    allow_reuse_address = True

    def server_bind(self):
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        return super().server_bind()


if __name__ == "__main__":
    handler = functools.partial(ArcadiaHandler, directory=WEB_DIR)
    server = DualStackServer(("::", 8770), handler)
    print("Arcadia 3D Atlas DualStack Server running on http://localhost:8770", flush=True)
    server.serve_forever()
