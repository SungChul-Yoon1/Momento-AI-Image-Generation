#!/bin/bash
# Start the HTTP server.
#
#     ./start.sh            # port 8000
#     PORT=9000 ./start.sh
#
# Models (Qwen/Qwen3-8B, black-forest-labs/FLUX.2-klein-base-4B, ~31 GB) are downloaded
# from Hugging Face on first run. Point HF_HOME at a fast local disk: loading Qwen from
# network storage took ~4 minutes per request in our setup.
set -e
cd "$(dirname "$0")"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
exec python -m uvicorn server:app --host 0.0.0.0 --port "${PORT:-8000}"
