"""
Integration guide: Using the data loader with JEPA models.

This module shows how to integrate the data loader with actual JEPA training code.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Tuple, Dict
import logging

logger = logging.getLogger(__name__)


class SimpleMLPEncoder(nn.Module):
    """
    Simple MLP encoder that processes state+action pairs.
    
    Takes concatenated state and action vectors and produces latent representations.
    """
    
    def __init__(
        self,
        state_dim: int = 29,
        action_dim: int = 8,
        latent_dim: int = 128,
        hidden_dims: Tuple[int, ...] = (256, 256),
        activation: str = "relu",
        use_layer_norm: bool = True,
    ):
        """
        Args:
            state_dim: Dimension of state vectors
            action_dim: Dimension of action vectors
            latent_dim: Dimension of latent representation
            hidden_dims: Tuple of hidden layer dimensions
            activation: Activation function ("relu", "gelu", etc.)
            use_layer_norm: Whether to use layer normalization
        """
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        
        input_dim = state_dim + action_dim
        
        # Build network
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(self._get_activation(activation))
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, latent_dim))
        
        self.net = nn.Sequential(*layers)
    
    @staticmethod
    def _get_activation(name: str):
        """Get activation function by name."""
        if name == "relu":
            return nn.ReLU()
        elif name == "gelu":
            return nn.GELU()
        elif name == "elu":
            return nn.ELU()
        else:
            raise ValueError(f"Unknown activation: {name}")
    
    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """
        Encode state+action pairs to latent space.
        
        Args:
            states: [*, state_dim]
            actions: [*, action_dim]
        
        Returns:
            Latent representation [*, latent_dim]
        """
        # Concatenate state and action
        x = torch.cat([states, actions], dim=-1)  # [*, state_dim + action_dim]
        return self.net(x)  # [*, latent_dim]


class SimpleGRUPredictor(nn.Module):
    """
    Simple GRU-based predictor for JEPA training.
    
    Predicts future latent representations given context and action history.
    """
    
    def __init__(
        self,
        latent_dim: int = 128,
        action_dim: int = 8,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.0,
    ):
        """
        Args:
            latent_dim: Dimension of latent representations
            action_dim: Dimension of action vectors
            hidden_dim: GRU hidden dimension
            num_layers: Number of GRU layers
            dropout: Dropout probability
        """
        super().__init__()
        
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        
        # GRU processes latent + action
        self.gru = nn.GRU(
            input_size=latent_dim + action_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, latent_dim)
    
    def forward(
        self,
        context_latent: torch.Tensor,  # [B, K, latent_dim]
        context_actions: torch.Tensor,  # [B, K, action_dim]
        target_actions: torch.Tensor,  # [B, M, action_dim]
    ) -> torch.Tensor:
        """
        Predict target latent representations.
        
        Args:
            context_latent: Latent encoding of context [B, K, latent_dim]
            context_actions: Actions in context window [B, K, action_dim]
            target_actions: Actions in target window [B, M, action_dim]
        
        Returns:
            Predicted latent representations [B, M, latent_dim]
        """
        B, K, _ = context_latent.shape
        M = target_actions.shape[1]
        
        # Concatenate latent + action
        gru_input = torch.cat([context_latent, context_actions], dim=-1)  # [B, K, latent_dim + action_dim]
        
        # Process context through GRU
        gru_out, hidden = self.gru(gru_input)  # gru_out: [B, K, hidden_dim], hidden: [num_layers, B, hidden_dim]
        
        # Use final hidden state to predict future
        final_hidden = hidden[-1]  # [B, hidden_dim]
        
        # Generate predictions for target window
        # We'll generate one prediction at a time, feeding back the prediction
        predictions = []
        current_hidden = hidden
        
        for t in range(M):
            # Create input: combine action with a zero latent (to be updated)
            # Alternative: use the previous prediction as input
            action_t = target_actions[:, t:t+1]  # [B, 1, action_dim]
            
            # Use previous output latent (or zero for first step)
            if t == 0:
                pred_latent = gru_out[:, -1:, :self.latent_dim]  # [B, 1, latent_dim] from last context
            else:
                pred_latent = predictions[-1]  # [B, 1, latent_dim]
            
            # Concatenate for GRU input
            gru_input_t = torch.cat([pred_latent, action_t], dim=-1)  # [B, 1, latent_dim + action_dim]
            
            # Step through GRU
            out_t, current_hidden = self.gru(gru_input_t, current_hidden)  # out_t: [B, 1, hidden_dim]
            
            # Project to latent space
            latent_pred_t = self.output_proj(out_t)  # [B, 1, latent_dim]
            predictions.append(latent_pred_t)
        
        # Stack predictions
        target_latent_pred = torch.cat(predictions, dim=1)  # [B, M, latent_dim]
        return target_latent_pred


class JEPATrainer:
    """
    Trainer class for JEPA on ant-maze data.
    
    Handles the training loop including:
    - Encoding context and target
    - Predicting future representations
    - Computing prediction loss
    """
    
    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        device: str = "cpu",
    ):
        """
        Args:
            encoder: Encoder network
            predictor: Predictor network
            device: Device to use ("cpu" or "cuda:0", etc.)
        """
        self.encoder = encoder.to(device)
        self.predictor = predictor.to(device)
        self.device = device
        
        self.criterion = nn.MSELoss()
    
    def compute_loss(self, batch) -> torch.Tensor:
        """
        Compute JEPA prediction loss for a batch.
        
        Args:
            batch: JEPATrajectoryBatch with:
                - context_states: [B, K, state_dim]
                - context_actions: [B, K, action_dim]
                - target_states: [B, M, state_dim]
                - target_actions: [B, M, action_dim]
        
        Returns:
            Loss value (scalar tensor)
        """
        # Move to device
        context_states = batch.context_states.to(self.device)
        context_actions = batch.context_actions.to(self.device)
        target_states = batch.target_states.to(self.device)
        target_actions = batch.target_actions.to(self.device)
        
        # Encode context
        context_latent = self.encoder(context_states, context_actions)  # [B, K, latent_dim]
        
        # Predict target latent
        target_latent_pred = self.predictor(
            context_latent,
            context_actions,
            target_actions
        )  # [B, M, latent_dim]
        
        # Encode target (ground truth)
        target_latent_true = self.encoder(target_states, target_actions)  # [B, M, latent_dim]
        
        # Compute prediction loss
        loss = self.criterion(target_latent_pred, target_latent_true)
        
        return loss
    
    def training_step(
        self,
        batch,
        optimizer: torch.optim.Optimizer,
    ) -> float:
        """
        Single training step.
        
        Args:
            batch: JEPATrajectoryBatch
            optimizer: PyTorch optimizer
        
        Returns:
            Loss value (as Python float)
        """
        # Forward pass
        loss = self.compute_loss(batch)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping (optional)
        torch.nn.utils.clip_grad_norm_(
            list(self.encoder.parameters()) + list(self.predictor.parameters()),
            max_norm=1.0
        )
        
        optimizer.step()
        
        return loss.item()
    
    def validation_step(self, batch) -> float:
        """
        Single validation step.
        
        Args:
            batch: JEPATrajectoryBatch
        
        Returns:
            Loss value (as Python float)
        """
        with torch.no_grad():
            loss = self.compute_loss(batch)
        return loss.item()


def example_training_loop():
    """
    Complete example showing how to train JEPA on ant-maze data.
    """
    from data import AntMazeJEPADataModule
    
    print("\n" + "="*70)
    print("JEPA Training Loop Example")
    print("="*70)
    
    # Configuration
    config = {
        "env_name": "antmaze-large-navigate-v0",
        "context_length": 8,
        "target_length": 8,
        "state_dim": 29,
        "action_dim": 8,
        "latent_dim": 128,
        "batch_size": 32,
        "learning_rate": 1e-3,
        "num_epochs": 10,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    
    print(f"\nConfiguration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # Load data
    print("\nLoading data...")
    data_module = AntMazeJEPADataModule(
        env_name=config["env_name"],
        context_length=config["context_length"],
        target_length=config["target_length"],
        train_batch_size=config["batch_size"],
    )
    # data_module.setup()  # Uncomment to use real data
    
    # Initialize models
    print("Initializing models...")
    encoder = SimpleMLPEncoder(
        state_dim=config["state_dim"],
        action_dim=config["action_dim"],
        latent_dim=config["latent_dim"],
        hidden_dims=(256, 256),
    )
    
    predictor = SimpleGRUPredictor(
        latent_dim=config["latent_dim"],
        action_dim=config["action_dim"],
        hidden_dim=256,
        num_layers=2,
    )
    
    # Initialize trainer
    trainer = JEPATrainer(
        encoder=encoder,
        predictor=predictor,
        device=config["device"],
    )
    
    # Initialize optimizer
    params = list(encoder.parameters()) + list(predictor.parameters())
    optimizer = torch.optim.Adam(params, lr=config["learning_rate"])
    
    # Training loop pseudocode
    print("\n" + "="*70)
    print("Training Loop Structure")
    print("="*70)
    print("""
    for epoch in range(num_epochs):
        # Training phase
        train_losses = []
        for batch in train_loader:
            loss = trainer.training_step(batch, optimizer)
            train_losses.append(loss)
        
        avg_train_loss = sum(train_losses) / len(train_losses)
        print(f"Epoch {epoch}: train_loss={avg_train_loss:.4f}")
        
        # Validation phase
        val_losses = []
        for batch in val_loader:
            loss = trainer.validation_step(batch)
            val_losses.append(loss)
        
        avg_val_loss = sum(val_losses) / len(val_losses)
        print(f"Epoch {epoch}: val_loss={avg_val_loss:.4f}")
        
        # Checkpointing
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(encoder.state_dict(), "best_encoder.pt")
            torch.save(predictor.state_dict(), "best_predictor.pt")
    """)
    
    print("\nKey training considerations:")
    print("1. Use exponential moving average (EMA) of encoder weights")
    print("2. Consider using VICReg loss for representation learning")
    print("3. Use momentum predictor (stop gradient)")
    print("4. Validate on held-out episodes")
    print("5. Monitor gradient flow and loss stability")


if __name__ == "__main__":
    # Test that models can process data in correct format
    print("\n" + "█"*70)
    print("JEPA Ant-Maze Training Integration")
    print("█"*70)
    
    # Create dummy data in correct format
    B, K, M = 4, 8, 8  # batch, context_length, target_length
    state_dim, action_dim, latent_dim = 29, 8, 128
    
    context_states = torch.randn(B, K, state_dim)
    context_actions = torch.randn(B, K, action_dim)
    target_states = torch.randn(B, M, state_dim)
    target_actions = torch.randn(B, M, action_dim)
    
    # Initialize models
    encoder = SimpleMLPEncoder(state_dim, action_dim, latent_dim)
    predictor = SimpleGRUPredictor(latent_dim, action_dim, hidden_dim=256)
    
    # Test forward pass
    print("\nTesting model forward pass...")
    context_latent = encoder(context_states, context_actions)
    print(f"✓ Encoder output: {context_latent.shape}")
    
    target_latent_pred = predictor(context_latent, context_actions, target_actions)
    print(f"✓ Predictor output: {target_latent_pred.shape}")
    
    target_latent_true = encoder(target_states, target_actions)
    print(f"✓ Target latent: {target_latent_true.shape}")
    
    # Compute loss
    criterion = nn.MSELoss()
    loss = criterion(target_latent_pred, target_latent_true)
    print(f"✓ Loss: {loss.item():.4f}")
    
    print("\n✓ All model integrations working correctly!")
    
    # Show training loop structure
    example_training_loop()
    
    print("\n" + "█"*70 + "\n")
