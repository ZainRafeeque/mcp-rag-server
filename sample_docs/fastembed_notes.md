# FastEmbed — Notes

FastEmbed is a lightweight embedding library from Qdrant. It runs ONNX-quantised models locally without pulling in PyTorch, which keeps install size small and start-up fast.

## Why Use It Here

- **Small footprint.** A typical install is well under 200 MB, compared to multiple gigabytes once PyTorch is involved.
- **CPU-friendly.** Designed to run inference on CPU at usable throughput, which is the right default for a portfolio-scale demo.
- **Familiar models.** Defaults like `BAAI/bge-small-en-v1.5` are the same backbones widely used in production RAG pipelines.

## Trade-offs

The trade-off versus a hosted embedding API is throughput on very large corpora and the slightly slower cold start when the ONNX model is first downloaded. For interactive desktop use against a few hundred to a few thousand chunks neither is noticeable.
