import torch
from cs336_basics.transformer_lm.helpers.weight_init import linear_weight_init
#from jaxtyping import TorchTensor
from einops import einsum, rearrange


class SiLU(torch.nn.Module):
    """
    SiLU activation function module.
    """
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.einsum("b ..., b ... -> b ...", x, torch.sigmoid(x))
        return out
       

class SwiGluFFN(torch.nn.Module):
    """
    Feed-Forward position wise network block.
    Attributes:
        d_model (int): hidden dimension of the model
        device (torch.device | None): Device to store the parameters on
        dtype (torch.dtype | None): Data type of the parameters
    """
    def __init__(self, d_model: int, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.d_ff = int(d_model * 8/3)
        self.w1 = torch.nn.Parameter(linear_weight_init(self.d_ff, d_model))
        self.w2 = torch.nn.Parameter(linear_weight_init(d_model, self.d_ff))
        self.w3 = torch.nn.Parameter(linear_weight_init(self.d_ff, self.d_model))

        self.silu = SiLU() 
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
        #silu_out = torch.einsum("b ...o, b ...o -> b ...o", silu_input_linear, torch.sigmoid(silu_input_linear))
        silu_out = self.silu(silu_input_linear)
        
        glu_input_linear = torch.einsum("o i , b ... i -> b ... o", self.w3, x)

        glu_out = torch.einsum("b ...o, b ...o -> b ...o", silu_out, glu_input_linear)

        swiglu_out = torch.einsum("i o, b ...o -> b ...i", self.w2, glu_out)

        return swiglu_out


class RotaryPositionalEmbedding(torch.nn.Module):
    """
    Rotary Positional Embedding module.
    Args:
        theta (float): Base frequency for the rotary embeddings
        d_k (int): Dimension of the key/query vectors
        max_seq_len (int): Maximum sequence length that the embedding can handle
        device (torch.device | None): Device to store the parameters on
    """
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self.theta = theta
        #self.theta = torch.deg2rad(torch.tensor(theta))  # Radians per token position

        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device

        self.i = torch.arange(self.max_seq_len, device=self.device)
        exponent = torch.tensor([(2*k - 2)/self.d_k for k in range(1, self.d_k//2 + 1)], device=self.device)
        self.den = torch.tensor([self.theta ** e for e in exponent], device=self.device)

        self.rotation_freq = torch.einsum("i, k -> i k", self.i, 1/self.den)
        #self.rotation_freq = torch.deg2rad(self.rotation_freq)

        print(type(self.rotation_freq))

        rotation_matrix= torch.Tensor([
            [
                [torch.cos(self.rotation_freq[i, k]), -torch.sin(self.rotation_freq[i, k])],
                [torch.sin(self.rotation_freq[i, k]), torch.cos(self.rotation_freq[i, k])]
            ]
            for i in range(self.max_seq_len) for k in range(self.d_k//2) 
        ])
        rotation_matrix_shaped = rearrange(rotation_matrix, '(i k) d1 d2 -> i k d1 d2', i=self.max_seq_len, k=self.d_k//2)
        self.register_buffer("rotation_matrix_shaped", rotation_matrix_shaped)
        

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # Implement the rotary positional embedding forward pass
        # Typically involves computing sinusoidal embeddings and applying them to the input
        # Here we just return the input for now as a placeholder
        x_pair = rearrange(x, '... seq_len (k1 k2) -> ... seq_len k1 k2', k2=2)
        rotation_matrix_selected = self.rotation_matrix_shaped[token_positions]
        x_pair_rotated = einsum(rotation_matrix_selected, x_pair, '... seq_len dk_2 d1 d2, ... seq_len dk_2 d2 -> ... seq_len dk_2 d1')
        x_vector_rotated = rearrange(x_pair_rotated,  '... seq_len dk_2 d2 -> ... seq_len (dk_2 d2)')

        return x_vector_rotated