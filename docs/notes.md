**Math notation (the handout).** A single input is a column vector $x \in \mathbb{R}^{d_{in}}$, and the layer is

$$y = Wx, \qquad W \in \mathbb{R}^{d_{out} \times d_{in}}$$

If you took that literally for a batch, you'd put the column vectors side by side, $X \in \mathbb{R}^{d_{in} \times B}$, and you'd be right that the batch ends up as the last axis.

**Tensor layout (PyTorch).** By convention, a batch is stored with the batch axes **first** and the features **last**: `[batch, seq, d_in]`. Each example is a **row**, and each row is contiguous in memory. That's the row-major point from earlier: one example's features sit next to each other.

**These describe the same computation.** Transposing both sides of the math gives

$$(Wx)^\top = x^\top W^\top$$

So "column vector times $W$ on the left" and "row vector times $W^\top$ on the right" produce the same numbers. The only difference is which layout you write them in. The handout states the math with column vectors because that's the textbook form. The weight is still stored as `[d_out, d_in]` to match the $W$ in that formula. But the inputs you receive are rows.

**Why this doesn't change your einsum.** Einsum doesn't care about rows versus columns. It only cares about which named axis gets summed and which ones survive. Your labels from before are already correct: input `[batch, seq, d_in]`, weight `[d_out, d_in]`. You never have to move the batch axis.
