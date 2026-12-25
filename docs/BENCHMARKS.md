

### Day 3 Benchmark — Embedder (bge-small-en-v1.5, batch=32 chunks)
| Backend | Disk (MB) | P50 (ms) | P95 (ms) | Speedup vs PT | Mean / Min Cosine |
| :--- | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 254.6 | 1705.6 | 1774.5 | 1.00x | 1.0000 / 1.0000 |
| ONNX FP32 | 126.9 | 1308.8 | 1342.8 | 1.30x | 1.0000 / 1.0000 |
| ONNX INT8 | 66.2 | 997.3 | 1041.0 | 1.71x | 0.9890 / 0.9806 |

### Day 3 Benchmark — Reranker (ms-marco-MiniLM-L-6-v2, 20 pairs)
| Backend | Disk (MB) | P50 (ms) | P95 (ms) | Speedup vs PT | Max Abs Err | Top-5 Match |       
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 173.4 | 568.7 | 580.3 | 1.00x | 0.0000 | 5/5 |
| ONNX FP32 | 86.8 | 445.7 | 459.4 | 1.28x | 0.0000 | 5/5 |


### Day 3 Benchmark — Embedder (bge-small-en-v1.5, batch=32 chunks) | INFERENCE__INTRA_OP_NUM_THREADS=8
| Backend | Disk (MB) | P50 (ms) | P95 (ms) | Speedup vs PT | Mean / Min Cosine |
| :--- | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 254.6 | 992.9 | 1029.5 | 1.00x | 1.0000 / 1.0000 |
| ONNX FP32 | 126.9 | 896.7 | 943.0 | 1.11x | 1.0000 / 1.0000 |
| ONNX INT8 | 66.2 | 649.2 | 674.6 | 1.53x | 0.9890 / 0.9806 |

### Day 3 Benchmark — Reranker (ms-marco-MiniLM-L-6-v2, 20 pairs)
| Backend | Disk (MB) | P50 (ms) | P95 (ms) | Speedup vs PT | Max Abs Err | Top-5 Match |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch FP32 | 173.4 | 336.7 | 355.4 | 1.00x | 0.0000 | 5/5 |
| ONNX FP32 | 86.8 | 302.9 | 314.1 | 1.11x | 0.0000 | 5/5 |
| ONNX INT8 | 56.0 | 211.6 | 235.2 | 1.59x | 0.4191 | 5/5 |