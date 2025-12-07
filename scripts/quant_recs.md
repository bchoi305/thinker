Quantization Recommendations

- Target: 7B–13B Llama-family GGUF models.
- Preferred quant:
  - Q6_K for best quality when memory permits
  - Q5_K_M for balanced quality/speed
- Use Metal acceleration with llama.cpp (n_gpu_layers=-1) on Apple Silicon.

