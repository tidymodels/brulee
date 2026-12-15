# saint attention_type validation

    Code
      brulee_saint(y ~ ., data = df, attention_type = "invalid")
    Condition
      Error in `brulee_saint()`:
      ! `attention_type` should be one of: "column", "row", and "both".

# saint default method errors on unsupported types

    Code
      brulee_saint(list(a = 1))
    Condition
      Error:
      ! `brulee_saint()` is not defined for a 'list'.

# saint gradient clipping argument validation

    Code
      brulee_saint(y ~ ., data = df, grad_norm_clip = -1)
    Condition
      Error in `brulee_saint()`:
      ! `grad_norm_clip` must be in the range (0, Inf].

---

    Code
      brulee_saint(y ~ ., data = df, grad_value_clip = -1)
    Condition
      Error in `brulee_saint()`:
      ! `grad_value_clip` must be in the range (0, Inf].

# saint gradient clipping prevents loss overflow

    Early stopping occurred at epoch 1 due to numerical overflow of the loss function.

# saint errors for the removed target_token argument

    Code
      brulee_saint(y ~ ., data = single_series, epochs = 2, target_token = FALSE,
      verbose = FALSE, device = "cpu")
    Condition
      Error in `brulee_saint()`:
      ! The `target_token` argument was removed.
      i The model always pools on the `[cls]` token.

