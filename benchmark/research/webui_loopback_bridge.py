"""Forward Windows loopback to WSL loopback without opening network interfaces."""
import os
import socket
import socketserver
import subprocess
import sys
import threading
from pathlib import Path


def relay():
    with socket.create_connection(('127.0.0.1', 8817), timeout=10) as target:
        target.settimeout(None)

        def upload():
            try:
                while data := os.read(sys.stdin.fileno(), 65536):
                    target.sendall(data)
            except OSError:
                pass
            finally:
                try:
                    target.shutdown(socket.SHUT_WR)
                except OSError:
                    pass

        threading.Thread(target=upload, daemon=True).start()
        while data := target.recv(65536):
            sys.stdout.buffer.write(data)
            sys.stdout.buffer.flush()


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        root = '/home/cuibing/projects/ARCAGI3/pipeline-new'
        child = subprocess.Popen(
            ['wsl.exe', '-d', 'Ubuntu', '--', root + '/.venv/bin/python',
             root + '/.local/webui_loopback_bridge.py', '--relay'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

        def download():
            try:
                while data := child.stdout.read1(65536):
                    self.request.sendall(data)
            except OSError:
                pass
            finally:
                try:
                    self.request.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

        threading.Thread(target=download, daemon=True).start()
        try:
            while data := self.request.recv(65536):
                child.stdin.write(data)
                child.stdin.flush()
        except (OSError, BrokenPipeError):
            pass
        finally:
            child.stdin.close()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.terminate()


if __name__ == '__main__':
    if '--relay' in sys.argv:
        relay()
    else:
        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        with Server(('127.0.0.1', 18817), Handler) as server:
            Path(__file__).with_suffix('.pid').write_text(str(os.getpid()))
            server.serve_forever()
