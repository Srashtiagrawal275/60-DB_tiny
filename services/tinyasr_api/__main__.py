import argparse

import uvicorn

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TinyASR API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()
    # One process: the pool already runs one engine process per job.
    uvicorn.run("services.tinyasr_api.app:app", host=args.host, port=args.port)
