import torch
from cs336_basics.transformer_lm.helpers.weight_init import linear_weight_init


class SiLU(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.einsum("b ..., b ... -> b ...", x, torch.sigmoid(x))
        return out

class SwiGluFFN(torch.nn.Module):
    """
    Feed-Forward position wise network block.
    Args:
        d_model: hidden dimension of the model
        device: torch.device | None = None Device to store the parameters on
        dtype: torch.dtype | None = None Data type of the parameters
    """
    def __init__(self, d_model: int, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = int(d_model * 8/3)
        self.w1 = torch.nn.Parameter(linear_weight_init(self.d_ff, d_model))
        self.w2 = torch.nn.Parameter(linear_weight_init(d_model, self.d_ff))
        self.w3 = torch.nn.Parameter(linear_weight_init(self.d_ff, self.d_model))
        if device is not None:
            self.w1 = self.w1.to(device)
            self.w2 = self.w2.to(device)
            self.w3 = self.w3.to(device)
        if dtype is not None:
            self.w1 = self.w1.to(dtype)
            self.w2 = self.w2.to(dtype)
            self.w3 = self.w3.to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Implement the feed-forward network forward pass
        # Typically consists of two linear layers with a non-linearity in between
        # Here we just return the input for now as a placeholder
        
        # x [batch, seq, d_model]
        # SiLU
        silu_input_linear = torch.einsum("o i , b ... i -> b ... o", self.w1, x)
        silu_out = torch.einsum("b ...o, b ...o -> b ...o", silu_input_linear, torch.sigmoid(silu_input_linear))
        
        
        glu_input_linear = torch.einsum("o i , b ... i -> b ... o", self.w3, x)

        glu_out = torch.einsum("b ...o, b ...o -> b ...o", silu_out, glu_input_linear)

        swiglu_out = torch.einsum("i o, b ...o -> b ...i", self.w2, glu_out)

        return swiglu_out