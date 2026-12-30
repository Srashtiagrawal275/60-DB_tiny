"""Serve only the browser demo on a loopback address."""
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from functools import partial
import webbrowser
root=Path(__file__).resolve().parent/'static'
class Handler(SimpleHTTPRequestHandler):
    extensions_map={**SimpleHTTPRequestHandler.extensions_map,'.mjs':'text/javascript','.wasm':'application/wasm'}
    def list_directory(self,path):
        self.send_error(403)
with ThreadingHTTPServer(('127.0.0.1',0),partial(Handler,directory=str(root))) as server:
    url='http://127.0.0.1:'+str(server.server_port)+'/'
    print('Serving 60db Model 2 at',url,'Press Ctrl+C to stop.')
    webbrowser.open(url)
    server.serve_forever()
