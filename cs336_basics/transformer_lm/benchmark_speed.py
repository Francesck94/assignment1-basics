from cs336_basics.transformer_lm.pre_norm_blocks import RotaryPositionalEmbedding, RotaryPositionalEmbeddingOpt
import cProfile
import torch

if __name__ == "__main__":
    profiler = cProfile.Profile()
    profiler.enable()
    rotary = RotaryPositionalEmbedding(theta=1000, d_k=8, max_seq_len=512)
    rotary_opt = RotaryPositionalEmbeddingOpt(theta=1000, d_k=8, max_seq_len=512)
    x = torch.randn(1, 512, 8)  # Example input tensor
    token_positions = torch.arange(512).unsqueeze(0)  # Example token positions
    y = rotary(x, token_positions)
    y_opt = rotary_opt(x, token_positions)
    print(rotary)
    print(rotary_opt)
    profiler.disable()
    profiler.print_stats()
