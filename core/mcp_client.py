
import json
import subprocess
import os
import sys
from typing import Any, Dict, List, Optional

class MCPClient:
    def __init__(self, command: str, args: List[str], env: Optional[Dict[str, str]] = None):
        self.command = command
        self.args = args
        self.env = env or os.environ.copy()
        self.process: Optional[subprocess.Popen] = None
        self._msg_id = 0

    def start(self):
        """Start the MCP server subprocess."""
        try:
            self.process = subprocess.Popen(
                [self.command] + self.args,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=sys.stderr,  # Pipe stderr to parent's stderr
                env=self.env,
                text=True,
                bufsize=0,  # Unbuffered
            )
            # Initialize handshake
            self._send_request("initialize", {
                "protocolVersion": "0.1.0",
                "capabilities": {},
                "clientInfo": {"name": "thinker-client", "version": "0.1.0"}
            })
            # Wait for initialize response (blocking for simplicity)
            resp = self._read_response()
            if resp.get("error"):
                raise RuntimeError(f"MCP Initialize failed: {resp['error']}")
            
            # Send initialized notification
            self._send_notification("notifications/initialized", {})
            
        except Exception as e:
            if self.process:
                self.process.kill()
            raise RuntimeError(f"Failed to start MCP server: {e}")

    def list_tools(self) -> List[Dict[str, Any]]:
        """List available tools from the server."""
        resp = self._send_request("tools/list", {})
        if resp.get("error"):
            print(f"Error listing tools: {resp['error']}")
            return []
        return resp.get("result", {}).get("tools", [])

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        """Call a tool on the server."""
        resp = self._send_request("tools/call", {
            "name": name,
            "arguments": arguments
        })
        if resp.get("error"):
            return f"Error: {resp['error']['message']}"
        return resp.get("result", {}).get("content", [])

    def stop(self):
        """Stop the server."""
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()

    def _send_request(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Send a JSON-RPC request and wait for response."""
        if not self.process or not self.process.stdin:
            raise RuntimeError("Server not running")
        
        self._msg_id += 1
        req = {
            "jsonrpc": "2.0",
            "id": self._msg_id,
            "method": method,
            "params": params
        }
        
        json_req = json.dumps(req)
        self.process.stdin.write(json_req + "\n")
        self.process.stdin.flush()
        
        # Read until we get the response with matching ID
        while True:
            resp = self._read_response()
            if resp.get("id") == self._msg_id:
                return resp
            # Ignore notifications or other IDs for now (simple sync client)

    def _send_notification(self, method: str, params: Dict[str, Any]):
        """Send a JSON-RPC notification (no response expected)."""
        if not self.process or not self.process.stdin:
            return
        
        req = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params
        }
        self.process.stdin.write(json.dumps(req) + "\n")
        self.process.stdin.flush()

    def _read_response(self) -> Dict[str, Any]:
        """Read a single JSON-RPC line from stdout."""
        if not self.process or not self.process.stdout:
            raise RuntimeError("Server not running")
            
        line = self.process.stdout.readline()
        if not line:
            raise EOFError("Server closed connection")
        
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            return {}
