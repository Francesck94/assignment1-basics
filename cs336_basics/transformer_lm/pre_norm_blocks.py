import torch
from cs336_basics.transformer_lm.helpers.weight_init import linear_weight_init
from jaxtyping import Float
from einops import einsum, rearrange, reduce
from typing import Optional


class SiLU(torch.nn.Module):
    """
    SiLU activation function module.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_sigmoid = torch.sigmoid(x)
        out = torch.einsum("b ..., b ... -> b ...", x, x_sigmoid)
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
        self.d_ff = int(d_model * 8 / 3)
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
        """
        Forward pass for the SwiGluFFN block.

        Args:
            x (torch.Tensor): Input tensor of shape (batch, sequence_length, d_model)

        Returns:
            torch.Tensor: Output tensor of shape (batch, sequence_length, d_model)
        """
        # Implement the feed-forward network forward pass
        # Typically consists of two linear layers with a non-linearity in between
        # Here we just return the input for now as a placeholder

        # x [batch, seq, d_model]
        # Linear transformation for SiLU input: W1 @ x.T
        silu_input_linear = torch.einsum("o i , b ... i -> b ... o", self.w1, x)
        # silu_out = torch.einsum("b ...o, b ...o -> b ...o", silu_input_linear, torch.sigmoid(silu_input_linear))
        silu_out = self.silu(silu_input_linear)  # [batch, seq, d_model]

        # Linear transformation for GLU input: W3 * x
        glu_input_linear = torch.einsum("o i , b ... i -> b ... o", self.w3, x)

        glu_out = torch.einsum("b ...o, b ...o -> b ... o", silu_out, glu_input_linear)

        swiglu_out = torch.einsum("i o, b ...o -> b ... i", self.w2, glu_out)

        return swiglu_out


# class RotaryPositionalEmbedding(torch.nn.Module):
#     """
#     A module for applying Rotary Positional Embedding to input tensors.
#     Attributes:
#         theta (float): Base frequency for the rotary embeddings
#         d_k (int): Dimension of the key/query vectors
#         max_seq_len (int): Maximum sequence length that the embedding can handle
#         device (torch.device | None): Device to store the parameters on
#         rotation_matrix_shaped (torch.Tensor): Precomputed rotation matrices for the rotary embeddings
#     """
#     def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
#         super().__init__()
#         self.theta = theta
#         #self.theta = torch.deg2rad(torch.tensor(theta))  # Radians per token position

#         self.d_k = d_k
#         self.max_seq_len = max_seq_len
#         self.device = device

#         self.i = torch.arange(self.max_seq_len, device=self.device)
#         exponent = torch.tensor([(2*k - 2)/self.d_k for k in range(1, self.d_k//2 + 1)], device=self.device)
#         self.den = torch.tensor([self.theta ** e for e in exponent], device=self.device)

#         self.rotation_freq = torch.einsum("i, k -> i k", self.i, 1/self.den)

#         #print(type(self.rotation_freq))

#         rotation_matrix= torch.Tensor([
#             [
#                 [torch.cos(self.rotation_freq[i, k]), -torch.sin(self.rotation_freq[i, k])],
#                 [torch.sin(self.rotation_freq[i, k]), torch.cos(self.rotation_freq[i, k])]
#             ]
#             for i in range(self.max_seq_len) for k in range(self.d_k//2)
#         ])
#         rotation_matrix_shaped = rearrange(rotation_matrix, '(i k) d1 d2 -> i k d1 d2', i=self.max_seq_len, k=self.d_k//2)
#         self.register_buffer("rotation_matrix_shaped", rotation_matrix_shaped)


#     def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
#         """
#         Apply rotary positional embedding to the input tensor.

#         Args:
#             x (torch.Tensor): Input tensor of shape (..., seq_len, d_k)
#             token_positions (torch.Tensor): Tensor containing token positions of shape (..., seq_len)

#         Returns:
#             torch.Tensor: Tensor with rotary positional embeddings applied, same shape as input x
#         """
#         # convert input tensor to pairs of size 2 for rotation
#         x_pair = rearrange(x, '... seq_len (k1 k2) -> ... seq_len k1 k2', k2=2)

#         # select the appropriate rotation matrices for the given token positions
#         rotation_matrix_selected = self.rotation_matrix_shaped[token_positions]

#         # apply the rotation matrices to the input pairs
#         x_pair_rotated = einsum(rotation_matrix_selected, x_pair, '... seq_len k d1 d2, ... seq_len k d2 -> ... seq_len k d1')

#         # reshaped back to the original input shape
#         x_vector_rotated = rearrange(x_pair_rotated,  '... seq_len k d2 -> ... seq_len (k d2)')

#         return x_vector_rotated


class RotaryPositionalEmbedding(torch.nn.Module):
    """
    A module for applying Rotary Positional Embedding to input tensors.
    Attributes:
        theta (float): Base frequency for the rotary embeddings
        d_k (int): Dimension of the key/query vectors
        max_seq_len (int): Maximum sequence length that the embedding can handle
        device (torch.device | None): Device to store the parameters on
        rotation_matrix_shaped (torch.Tensor): Precomputed rotation matrices for the rotary embeddings
    """

    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        self.theta = theta
        # self.theta = torch.deg2rad(torch.tensor(theta))  # Radians per token position

        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device

        i = torch.arange(self.max_seq_len, device=self.device)
        # exponent = torch.tensor([(2*k - 2)/self.d_k for k in range(1, self.d_k//2 + 1)], device=self.device)
        # self.den = torch.tensor([self.theta ** e for e in exponent], device=self.device)
        exponent = torch.arange(0, self.d_k // 2, device=self.device) * 2 / self.d_k
        den = self.theta**exponent

        self.rotation_freq = torch.einsum("i, k -> i k", i, 1 / den)

        cos_freq = torch.cos(self.rotation_freq)
        sin_freq = torch.sin(self.rotation_freq)
        self.register_buffer("cos_freq", cos_freq)
        self.register_buffer("sin_freq", sin_freq)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        """
        Apply rotary positional embedding to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (..., seq_len, d_k)
            token_positions (torch.Tensor): Tensor containing token positions of shape (..., seq_len)

        Returns:
            torch.Tensor: Tensor with rotary positional embeddings applied, same shape as input x
        """
        # convert input tensor to pairs of size 2 for rotation
        x_pair = rearrange(x, "... seq_len (k1 k2) -> ... seq_len k1 k2", k2=2)

        # select the appropriate rotation matrices for the given token positions
        # rotation_matrix_selected = self.rotation_matrix_shaped[token_positions]

        # apply the rotation matrices to the input pairs
        # x_pair_rotated = torch.zeros_like(x_pair)
        cos_value = self.cos_freq[token_positions]
        sin_value = self.sin_freq[token_positions]
        x_pair_even = x_pair[..., 0] * cos_value - x_pair[..., 1] * sin_value
        x_pair_odd = x_pair[..., 0] * sin_value + x_pair[..., 1] * cos_value

        # reshaped back to the original input shape
        x_pair_rotated = torch.stack([x_pair_even, x_pair_odd], dim=-1)
        x_vector_rotated = rearrange(x_pair_rotated, "... seq_len k d2 -> ... seq_len (k d2)")

        return x_vector_rotated


class Softmax(torch.nn.Module):
    """
    Compute the softmax of the input tensor along the specified dimension.
    This implementation is numerically stable by subtracting the maximum value
    along the specified dimension before exponentiation.
    """

    def __init__(self, device=None):
        super().__init__()
        self.device = device

    def forward(self, x: torch.Tensor, i: int) -> torch.Tensor:
        """
        Compute the softmax of the input tensor along the specified dimension i.

        Args:
            x (torch.Tensor): Input tensor.
            i (int): Dimension along which to compute the softmax.

        Returns:
            torch.Tensor: Softmax of the input tensor along dimension i.
        """
        # select i dimension
        # x_i = torch.select(x, index=i)
        if self.device:
            x = x.to(self.device)

        x_max, _ = x.max(dim=i, keepdim=True)
        x_normalized = x - x_max
        x_exp = torch.exp(x_normalized)
        x_sum = x_exp.sum(dim=i, keepdim=True)
        return x_exp / x_sum


class ScaledDotProductAttention(torch.nn.Module):
    """
    A module for applying the scaled dot production attention to the input data.

    The module takes as input keys, queries and values.
    It can also accepts an optional user-provided boolean mask. 
    The mask should have True for positions that are allowed to attend and False for positions that should be masked.

    Shapes:
     - Query, Key, Values: (batch_size, ..., seq_len, d_v) where ... represents any number of other-batch like dimension
     - Mask: (seq_len, seq_len)
    """

    def __init__(self, device=None):
        super().__init__()
        self.device = device
        self.softmax = Softmax(device=self.device)

    def forward(
        self,
        query: Float[torch.Tensor, "batch_size ... seq_len d_k"],
        keys: Float[torch.Tensor, "batch_size ... seq_len d_k"],
        values: Float[torch.Tensor, "batch_size ... seq_len d_v"],
        mask: Optional[Float[torch.Tensor, "seq_len seq_len"]] = None,
    ) -> Float[torch.Tensor, "batch_size ... d_v"]:

        dim = query.shape[-1]

        if self.device:
            query = query.to(self.device)
            keys = keys.to(self.device)
            values = values.to(self.device)

            if mask:
                mask = mask.to(self.device)

        # transpose the query -  commented this, since it can be avoided using einsum
        # query_transposed = rearrange(query, "batch_size ... seq_len d_k -> batch_size ... d_k seq_len")

        # dot product: Q^T K
        # scores = torch.einsum("b ... d n, b ... m d -> b ... n m", query_transposed, keys)

        scores = torch.einsum(
            "b ... n d, b ... m d -> b ... n m", query, keys
        )  # n = seq_len of query, m = seq_len of key

        scores /= torch.sqrt(torch.tensor(dim))

        if mask is not None:
            # Complement the mask to indicate positions that should be masked (False)
            scores = scores.masked_fill(~mask, -torch.inf)

        soft_score = self.softmax(scores, i=-1)

        # print("soft scores: ", soft_score)

        att_vectors = torch.einsum("b ... n m, b ... m d -> b ... n d", soft_score, values)

        return att_vectors


class MultiHeadSelfAttention(torch.nn.Module):
    """
    A module for applying MultiHead Self Attention.
    Folllowing Vaswani et al. [2017], dk = dv = dmodel/h.

    Attributes:
        d_model (int): Dimensionality of the Transformer block inputs.
        num_heads (int): Number of heads to use in multi-head self-attention.

    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        theta: Optional[Float] = None,
        max_seq_len: Optional[int] = None,
        device=None,
    ):

        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads
        self.device = device

        self.d_k = int(self.d_model / self.num_heads)
        self.d_v = self.d_k

        # self.max_seq_len = max_seq_len
        self.weight_q = torch.nn.Parameter(linear_weight_init(int(self.num_heads * self.d_k), self.d_model))
        self.weight_k = torch.nn.Parameter(linear_weight_init(int(self.num_heads * self.d_k), self.d_model))
        self.weight_v = torch.nn.Parameter(linear_weight_init(int(self.num_heads * self.d_v), self.d_model))

        # self.weight_q = rearrange(self.weight_q, "(n_heads d_k) d_model -> n_heads d_k d_model", d_k=self.d_k)
        # self.weight_k = rearrange(self.weight_k, "(n_heads d_k) d_model -> n_heads d_k d_model", d_k = self.d_k)
        # self.weight_v = rearrange(self.weight_v, "(n_heads d_v) d_model -> n_heads d_v d_model", d_v=self.d_v)

        self.weight_o = torch.nn.Parameter(linear_weight_init(self.d_model, int(self.num_heads * self.d_v)))

        # For RoPe
        self.theta = theta
        self.max_seq_len = max_seq_len

        if self.device:
            self.weight_q = self.weight_q.to(device)
            self.weight_k = self.weight_k.to(device)
            self.weight_v = self.weight_v.to(device)
            self.weight_o = self.weight_o.to(device)

        self.sda = ScaledDotProductAttention(device=device)

        if self.theta is not None and self.max_seq_len is not None:
            self.rope = RotaryPositionalEmbedding(theta=self.theta, d_k=self.d_k, max_seq_len=self.max_seq_len)
        else:
            self.rope = None

    def forward(
        self, x: Float[torch.Tensor, "... seq_len d_model"], pos_ids: Optional[torch.Tensor] = None, **kwargs
    ) -> torch.Tensor:

        q = einsum(self.weight_q, x, "h_d_k d_model, ... seq_len d_model ->  ... seq_len h_d_k")
        k = einsum(self.weight_k, x, "h_d_k d_model, ... seq_len d_model ->  ... seq_len h_d_k")
        v = einsum(self.weight_v, x, "h_d_v d_model, ... seq_len d_model ->  ... seq_len h_d_v")

        q = rearrange(q, "... seq_len (h d_k) -> ... h seq_len d_k", h=self.num_heads)
        k = rearrange(k, "... seq_len (h d_k) -> ... h seq_len d_k", h=self.num_heads)
        v = rearrange(v, "... seq_len (h d_v) -> ... h seq_len d_v", h=self.num_heads)

        seq_len = x.shape[-2]

        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1)
        mask = torch.Tensor.bool(mask)
        #mask = ~mask

        if (self.rope is not None) and (pos_ids is not None):
            q = self.rope(q, pos_ids)
            k = self.rope(k, pos_ids)

        att_score_heads = self.sda(q, k, v, mask)

        out_new = rearrange(att_score_heads, "... h seq_len d_v -> ... seq_len (h d_v)")
        mha_out = einsum(self.weight_o, out_new, "d_model h_d_v, ... seq_len (h_d_v) -> ... seq_len d_model")

        return mha_out


class MultiHeadSelfAttentionV2(torch.nn.Module):
    """
    A module for applying MultiHead Self Attention.
    Folllowing Vaswani et al. [2017], dk = dv = dmodel/h.

    Attributes:
        d_model (int): Dimensionality of the Transformer block inputs.
        num_heads (int): Number of heads to use in multi-head self-attention.

    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        theta: Optional[Float] = None,
        max_seq_len: Optional[int] = None,
        device=None,
    ):

        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads
        self.device = device

        self.d_k = int(self.d_model / self.num_heads)
        self.d_v = self.d_k

        # self.max_seq_len = max_seq_len
        weight_q = linear_weight_init(int(self.num_heads * self.d_k), self.d_model)
        weight_k = linear_weight_init(int(self.num_heads * self.d_k), self.d_model)
        weight_v = linear_weight_init(int(self.num_heads * self.d_v), self.d_model)

        self.weight_o = torch.nn.Parameter(linear_weight_init(self.d_model, int(self.num_heads * self.d_v)))
        self.weight_proj = torch.nn.Parameter(torch.concat([weight_q, weight_k, weight_v], dim=0))

        # For RoPe
        self.theta = theta
        self.max_seq_len = max_seq_len

        if self.device:
            self.weight_proj = self.weight_proj.to(device)
            self.weight_o = self.weight_o.to(device)


        self.sda = ScaledDotProductAttention(device=device)

        if self.max_seq_len is not None:
            self.register_buffer("mask", ~torch.triu(
                        torch.ones(max_seq_len, max_seq_len, device=device, dtype=torch.bool),
                        diagonal=1))

        if self.theta is not None and self.max_seq_len is not None:
            self.rope = RotaryPositionalEmbedding(theta=self.theta, d_k=self.d_k, max_seq_len=self.max_seq_len)
        else:
            self.rope = None

    def forward(
        self, x: Float[torch.Tensor, "... seq_len d_model"], pos_ids: Optional[torch.Tensor] = None, **kwargs
    ) -> torch.Tensor:

        # q = einsum(self.weight_q, x, "h_d_k d_model, ... seq_len d_model ->  ... seq_len h_d_k")
        # k = einsum(self.weight_k, x, "h_d_k d_model, ... seq_len d_model ->  ... seq_len h_d_k")
        # v = einsum(self.weight_v, x, "h_d_v d_model, ... seq_len d_model ->  ... seq_len h_d_v")

        # q = rearrange(q, "... seq_len (h d_k) -> ... h seq_len d_k", h=self.num_heads)
        # k = rearrange(k, "... seq_len (h d_k) -> ... h seq_len d_k", h=self.num_heads)
        # v = rearrange(v, "... seq_len (h d_v) -> ... h seq_len d_v", h=self.num_heads)

        out = einsum(self.weight_proj, x, "d d_model, ... seq_len d_model -> ... seq_len d")
        q, k, v = torch.split(
            out, [self.num_heads * self.d_k, self.num_heads * self.d_k, self.num_heads * self.d_v], dim=-1
        )
        q = rearrange(q, "... seq_len (h d_k) -> ... h seq_len d_k", h=self.num_heads)
        k = rearrange(k, "... seq_len (h d_k) -> ... h seq_len d_k", h=self.num_heads)
        v = rearrange(v, "... seq_len (h d_v) -> ... h seq_len d_v", h=self.num_heads)

        seq_len = x.shape[-2]

        ### Create an attention mask for causal attention (upper triangular part is masked)
        # Example of a causal attention mask for a sequence of length 6
        # [[ True, False, False, False, False, False],
        # [ True,  True, False, False, False, False],
        # [ True,  True,  True, False, False, False],
        # [ True,  True,  True,  True, False, False],
        # [ True,  True,  True,  True,  True, False],
        # [ True,  True,  True,  True,  True,  True]])
        
        # Commented since it is now handled by the pre-registered buffer `self.mask`
        if self.mask is None:
            mask = ~torch.triu(
                torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
                diagonal=1)
        else:
            mask = self.mask[:seq_len, :seq_len]

        if (self.rope is not None) and (pos_ids is not None):
            q = self.rope(q, pos_ids)
            k = self.rope(k, pos_ids)

        att_score_heads = self.sda(q, k, v, mask)

        out_new = rearrange(att_score_heads, "... h seq_len d_v -> ... seq_len (h d_v)")
        mha_out = einsum(self.weight_o, out_new, "d_model h_d_v, ... seq_len (h_d_v) -> ... seq_len d_model")

        return mha_out
