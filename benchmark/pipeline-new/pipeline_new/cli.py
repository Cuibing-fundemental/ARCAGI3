from __future__ import annotations

import argparse
from pathlib import Path

from .common import ROOT, write_json


def main():
    parser = argparse.ArgumentParser(description="Run the local seven-stage generation workbench")
    parser.add_argument("command", choices=["serve", "schemas"], nargs="?", default="serve")
    parser.add_argument("--port", type=int, default=8817)
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    if args.command == "schemas":
        from .models import SCHEMAS
        for name, model in SCHEMAS.items():
            write_json(ROOT / "schemas" / (name + ".schema.json"), model.model_json_schema())
        print("JSON schemas written")
    else:
        import uvicorn
        from .app import create_app
        print(f"Pipeline New: http://{args.host}:{args.port}")
        allow_remote_hosts = args.host not in {"localhost", "127.0.0.1", "::1"}
        uvicorn.run(create_app(args.data_dir, allow_remote_hosts=allow_remote_hosts),
                    host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()
