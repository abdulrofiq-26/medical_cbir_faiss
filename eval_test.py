import json
import sys
import urllib.request

port = sys.argv[1] if len(sys.argv) > 1 else "8001"
body = json.dumps({"model": "mobilenetv3", "top_k": 5}).encode()
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/api/evaluate",
    data=body,
    headers={"Content-Type": "application/json"},
    method="POST",
)
try:
    with urllib.request.urlopen(req, timeout=600) as resp:
        print(resp.status)
        print(resp.read().decode()[:500])
except urllib.error.HTTPError as e:
    print("HTTP", e.code)
    print(e.read().decode()[:2000])
