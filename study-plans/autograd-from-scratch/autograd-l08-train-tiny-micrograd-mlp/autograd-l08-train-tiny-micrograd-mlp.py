import torch

def train_tiny_micrograd_mlp(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
    learning_rate: float,
    steps: int
) -> tuple:
    """
    Returns final predictions, final loss, trained weights, trained biases, and pre-update loss history.
    """
    with torch.no_grad():
        trained_weights = [w.detach().clone() for w in weights]
        trained_biases = [b.detach().clone() for b in biases]
        num_layers = len(trained_weights)

        def forward(x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
            activations = [x]
            h = x
            for w, b in zip(trained_weights, trained_biases):
                h = torch.tanh(h @ w.transpose(0, 1) + b)
                activations.append(h)
            preds = h.squeeze(-1)
            loss = ((preds - targets) ** 2).sum()
            return activations, preds, loss

        loss_history = []
        for _ in range(steps):
            activations, preds, loss = forward(inputs)
            loss_history.append(loss)

            # Manual backward pass using the chain rule
            grad_h = (2 * (preds - targets)).unsqueeze(-1)
            for layer_idx in range(num_layers - 1, -1, -1):
                h_curr = activations[layer_idx + 1]
                h_prev = activations[layer_idx]
                w_curr = trained_weights[layer_idx]

                grad_z = grad_h * (1 - h_curr ** 2)
                grad_w = grad_z.transpose(0, 1) @ h_prev
                grad_b = grad_z.sum(dim=0)

                if layer_idx > 0:
                    grad_h = grad_z @ w_curr

                trained_weights[layer_idx] = w_curr - learning_rate * grad_w
                trained_biases[layer_idx] = trained_biases[layer_idx] - learning_rate * grad_b

        _, final_preds, final_loss = forward(inputs)
        return final_preds, final_loss, trained_weights, trained_biases, loss_history