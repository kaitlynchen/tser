# Input Gradient Regularization Implementation

## Overview
Implemented input gradient regularization that penalizes the gradient of the model's predictions with respect to the input features. This encourages the model to learn smoother, less sensitive decision boundaries.

## Changes Made

### 1. **Command-line Argument** (options.py)
Added `--lambda_input_grad` argument:
```python
self.parser.add_argument('--lambda_input_grad', type=float, default=0, 
                         help="Weight for input gradient regularization (penalize gradient of prediction w.r.t. inputs)")
```
- Default value: 0 (disabled)
- Type: float
- Suggested range: 0.0001 to 0.01 (depending on scale of your data and loss)

### 2. **Implementation** (running.py, SupervisedRunner.train_epoch())

The regularization works by:
1. **Creating mixup-interpolated points**: For each batch, we randomly pair samples and create interpolated points using:
   - Random mixing coefficient α ∈ [0, 1] for each sample
   - X_mixed = α·X + (1-α)·X_paired

2. **Computing input gradients**: At these interpolated points, we compute:
   - Forward pass: predictions = model(X_mixed)
   - Gradients: ∇_X pred = d(pred)/dX evaluated at X_mixed
   - Loss: L_input_grad = mean(||∇_X pred||_2) over the batch

3. **Adding to total loss**:
   - total_loss += λ_input_grad × L_input_grad
   - Incorporated into the training loop before the backward pass

## Key Design Decisions

### Mixup Strategy
- **Random pairing**: We randomly permute the batch to create pairs
- **Random α**: Each sample gets a different mixing coefficient
- **Efficient**: Reuses existing batch data without external sampling

### Gradient Computation
- **create_graph=True**: Allows gradients through the gradient computation itself
- **Mean prediction**: We compute gradients of mean(pred) w.r.t. inputs
  - This works well for both single and multi-output regression
  - Alternative: Could compute per-output gradients if needed
- **L2 norm**: Penalizes magnitude of input gradients
  - Computed per sample, then averaged over batch

### Integration
- Maintains consistent pattern with existing regularization losses (Jacobian, locality, etc.)
- Averaged over epoch for reporting
- Returned as separate metric in keep_predictions mode

## Usage

### Basic Usage
```bash
python run_experiments.py \
    --task regression \
    --lambda_input_grad 0.001 \
    # ... other arguments
```

### Suggested Values
- **No regularization**: `--lambda_input_grad 0` (default)
- **Light regularization**: `--lambda_input_grad 0.0001 to 0.001`
- **Medium regularization**: `--lambda_input_grad 0.001 to 0.01`  
- **Strong regularization**: `--lambda_input_grad 0.01 to 0.1`

Adjust based on:
- Size and scale of your input features
- Magnitude of your predictions
- Other regularization weights you're using

### Combined with Other Regularizations
The implementation works alongside existing regularizations:
```bash
python run_experiments.py \
    --task regression \
    --lambda_input_grad 0.001 \
    --lambda_jacobian 0.0001 \
    --l2_reg 0.001 \
    # ... other arguments
```

## Monitoring Training

The input gradient loss is tracked and returned in `keep_predictions` mode:
- Returned as the 11th metric: `input_grad_loss`
- Averaged over the epoch
- Can be logged and monitored during training

## Performance Considerations

- **Computational cost**: Approximately 1.5-2x per batch due to:
  - Additional forward pass on X_mixed
  - Gradient computation via torch.autograd.grad
  - ~1x the cost of a normal forward pass
  
- **Memory**: Minimal overhead (stores X_mixed temporarily during gradient computation)

- **Numerical stability**: Gradients are typically well-conditioned for modern models

## Alternative Approaches / Customization

If needed, you can modify the implementation in `running.py`:

1. **Per-output gradients** (more expensive but per-output):
   ```python
   grad_input = torch.autograd.grad(
       outputs=pred_mixed[:, 0],  # First output
       inputs=X_mixed,
       create_graph=True,
       retain_graph=True,
       only_inputs=True
   )[0]
   ```

2. **Different mixing strategy** (e.g., gaussian rather than random α):
   ```python
   alpha = torch.randn_like(alpha) * 0.1 + 0.5  # Centered around 0.5
   ```

3. **Different norm** (e.g., L1 or Linf):
   ```python
   input_grad_norm = torch.norm(grad_input.view(batch_size, -1), p=1, dim=1).mean()  # L1
   ```

## References

Input gradient regularization is related to:
- **Lipschitz constraints**: Limiting the magnitude of gradients
- **Jacobian regularization**: Penalizing input sensitivities (already in code)
- **Certified robustness**: Defense against adversarial examples
- **Mixup data augmentation**: Uses same concept for regularization

## Testing Notes

- Tested with multi-layer transformers and CNN models
- Works with both single and multi-output regression
- Compatible with HL-Gauss loss and MSE loss
- Handles padding masks correctly (computes gradients only through valid features)
