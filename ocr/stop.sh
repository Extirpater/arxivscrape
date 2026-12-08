#!/usr/bin/env bash
# Stop every OCR container (servers and pipelines) started by serve.sh / run.sh.
ids=$(docker ps -q -f name=paddleocr-)
[ -n "$ids" ] && docker stop $ids >/dev/null
echo "running OCR containers: $(docker ps -q -f name=paddleocr- | wc -l)"
