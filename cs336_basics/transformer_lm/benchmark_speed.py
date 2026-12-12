from cs336_basics.transformer_lm.pre_norm_blocks import RotaryPositionalEmbedding, MultiHeadSelfAttentionV2
import cProfile
import torch
import argparse

def arg_parse():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rope", type=bool, default=False)
    parser.add_argument("--mha", type=bool, default=True)
    return parser.parse_args()

if __name__ == "__main__":
    profiler = cProfile.Profile()
    profiler.enable()
    x = torch.randn(1, 512, 8)  # Example input tensor
    token_positions = torch.arange(512).unsqueeze(0)  # Example token positions
    args = arg_parse()

    if args.rope:
        rotary = RotaryPositionalEmbedding(theta=1000, d_k=8, max_seq_len=512)

        y = rotary(x, token_positions)
        print(rotary)

    if args.mha:
        mha = MultiHeadSelfAttentionV2(d_model=8, num_heads=2)
        in_features = torch.randn(1, 512, 8)
        out = mha(in_features)
        print(out)
    profiler.disable()
    profiler.print_stats()
