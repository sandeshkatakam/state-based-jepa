"""
JEPA Model + Data Loader Integration Guide

This file demonstrates how to use the JEPA models (models.py) with the
data loader (data.py) for complete training pipeline.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Tuple, Dict
import logging

# Import custom modules
from data import (
    AntMazeJEPADataModule,
    JEPATrajectoryBatch,
)
from models import (
    JEPAModel,
    JEPAConfig,
    EncoderConfig,
    PredictorConfig,
    build_jepa_model,
    get_model_summary,
)

logger = logging.getLogger(__name__)


# ============================================================================
# Loss Functions (Placeholder - to be implemented)
# ============================================================================

class JEPALoss(nn.Module):
    """
    JEPA Training Loss.
    
    Main loss: MSE between predicted and true latent representations.
    Optional: Auxiliary losses (VICReg, IDM, etc.)
    """
    
    def __init__(
        self,
        use_vicreg: bool = False,
        use_idm: bool = False,
        prediction_weight: float = 1.0,
        vicreg_weight: float = 0.1,
        idm_weight: float = 0.1,
    ):
        super().__init__()
        self.use_vicreg = use_vicreg
        self.use_idm = use_idm
        self.prediction_weight = prediction_weight
        self.vicreg_weight = vicreg_weight
        self.idm_weight = idm_weight
    
    def forward(
        self,
        target_latent_pred: torch.Tensor,  # [B, M, latent_dim]
        target_latent_true: torch.Tensor,  # [B, M, latent_dim]
    ) -> Dict[str, torch.Tensor]:
        """
        Compute JEPA loss.
        
        Args:
            target_latent_pred: Predicted latents from model
            target_latent_true: Ground truth latents (from EMA encoder)
        
        Returns:
            Dict with loss components
        """
        # Main prediction loss
        pred_loss = F.mse_loss(target_latent_pred, target_latent_true)
        
        losses = {
            "prediction": pred_loss * self.prediction_weight,
            "total": pred_loss * self.prediction_weight,
        }
        
        # Optional: VICReg loss (for representation quality)
        if self.use_vicreg:
            vicreg_loss = self._vicreg_loss(target_latent_pred, target_latent_true)
            losses["vicreg"] = vicreg_loss * self.vicreg_weight
            losses["total"] = losses["total"] + losses["vicreg"]
        
        # Optional: Inverse dynamics loss
        if self.use_idm:
            # IDM predicts actions from state pairs
            # Placeholder - implement based on your needs
            pass
        
        return losses
    
    @staticmethod
    def _vicreg_loss(z_pred: torch.Tensor, z_true: torch.Tensor) -> torch.Tensor:
        """VICReg loss for representation learning (placeholder)."""
        # Flatten batch and time dimensions
        z_pred_flat = z_pred.reshape(-1, z_pred.shape[-1])
        z_true_flat = z_true.reshape(-1, z_true.shape[-1])
        
        # Invariance term: MSE
        invariance = F.mse_loss(z_pred_flat, z_true_flat)
        
        # Variance term: encourage diversity
        # var_loss = max(0, 1 - std(z))
        
        # Covariance term: decorrelation
        # cov_loss = off_diagonal_covariance
        
        # For now, just return invariance
        return invariance


# ============================================================================
# Trainer Class
# ============================================================================

class JEPATrainer:
    """
    Trainer for JEPA models on ant-maze data.
    
    Handles:
    - Forward/backward passes
    - Loss computation
    - EMA updates
    - Logging
    """
    
    def __init__(
        self,
        model: JEPAModel,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler = None,
        loss_fn: JEPALoss = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        grad_clip_norm: float = 1.0,
    ):
        """
        Args:
            model: JEPAModel instance
            optimizer: PyTorch optimizer
            scheduler: Learning rate scheduler
            loss_fn: Loss function
            device: Device to use
            grad_clip_norm: Gradient clipping threshold
        """
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn or JEPALoss()
        self.device = device
        self.grad_clip_norm = grad_clip_norm
        
        self.step = 0
        self.epoch = 0
    
    def train_step(
        self,
        batch: JEPATrajectoryBatch,
    ) -> Dict[str, float]:
        """
        Single training step.
        
        Args:
            batch: Batch from data loader
        
        Returns:
            Dict with loss values
        """
        # Move batch to device
        context_states = batch.context_states.to(self.device)
        context_actions = batch.context_actions.to(self.device)
        target_states = batch.target_states.to(self.device)
        target_actions = batch.target_actions.to(self.device)
        
        # Forward pass
        output = self.model(
            context_states,
            context_actions,
            target_states,
            target_actions,
        )
        
        # Compute loss
        losses = self.loss_fn(
            output.target_latent_pred,
            output.target_latent_true,
        )
        
        total_loss = losses["total"]
        
        # Backward pass
        self.optimizer.zero_grad()
        total_loss.backward()
        
        # Gradient clipping
        if self.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=self.grad_clip_norm,
            )
        
        self.optimizer.step()
        
        # Update EMA
        self.model.update_ema()
        
        self.step += 1
        
        # Return losses as floats
        return {k: v.item() if isinstance(v, torch.Tensor) else v 
                for k, v in losses.items()}
    
    def val_step(
        self,
        batch: JEPATrajectoryBatch,
    ) -> Dict[str, float]:
        """
        Single validation step (no gradients).
        
        Args:
            batch: Batch from data loader
        
        Returns:
            Dict with loss values
        """
        with torch.no_grad():
            # Move batch to device
            context_states = batch.context_states.to(self.device)
            context_actions = batch.context_actions.to(self.device)
            target_states = batch.target_states.to(self.device)
            target_actions = batch.target_actions.to(self.device)
            
            # Forward pass
            output = self.model(
                context_states,
                context_actions,
                target_states,
                target_actions,
            )
            
            # Compute loss
            losses = self.loss_fn(
                output.target_latent_pred,
                output.target_latent_true,
            )
        
        return {k: v.item() if isinstance(v, torch.Tensor) else v 
                for k, v in losses.items()}
    
    def train_epoch(
        self,
        train_loader: DataLoader,
    ) -> Dict[str, float]:
        """
        Run one training epoch.
        
        Args:
            train_loader: Training data loader
        
        Returns:
            Average losses over epoch
        """
        self.model.train()
        
        losses_all = {}
        num_batches = 0
        
        for batch_idx, batch in enumerate(train_loader):
            losses = self.train_step(batch)
            
            # Accumulate losses
            for key, val in losses.items():
                if key not in losses_all:
                    losses_all[key] = 0.0
                losses_all[key] += val
            
            num_batches += 1
            
            # Log every N batches
            if (batch_idx + 1) % 10 == 0:
                print(f"Batch {batch_idx + 1}: loss={losses['total']:.4f}")
        
        # Average losses
        avg_losses = {k: v / num_batches for k, v in losses_all.items()}
        
        self.epoch += 1
        
        return avg_losses
    
    def validate(
        self,
        val_loader: DataLoader,
    ) -> Dict[str, float]:
        """
        Run validation over entire dataset.
        
        Args:
            val_loader: Validation data loader
        
        Returns:
            Average losses over validation set
        """
        self.model.eval()
        
        losses_all = {}
        num_batches = 0
        
        for batch in val_loader:
            losses = self.val_step(batch)
            
            # Accumulate losses
            for key, val in losses.items():
                if key not in losses_all:
                    losses_all[key] = 0.0
                losses_all[key] += val
            
            num_batches += 1
        
        # Average losses
        avg_losses = {k: v / num_batches for k, v in losses_all.items()}
        
        return avg_losses


# ============================================================================
# Example Usage
# ============================================================================

def example_complete_training_setup():
    """
    Complete example showing how to setup training with data loader + model.
    """
    print("\n" + "="*70)
    print("Complete JEPA Training Setup Example")
    print("="*70)
    
    # Step 1: Setup data
    print("\n1. Setting up data loader...")
    data_module = AntMazeJEPADataModule(
        env_name="antmaze-large-navigate-v0",
        context_length=8,
        target_length=8,
        train_batch_size=32,
        val_batch_size=64,
        num_workers=4,
    )
    # data_module.setup()  # Uncomment to load real data
    
    # For demo, use synthetic dimensions
    state_dim, action_dim = 29, 8
    print(f"✓ Data module created (state_dim={state_dim}, action_dim={action_dim})")
    
    # Step 2: Create model
    print("\n2. Creating JEPA model...")
    model = build_jepa_model(
        state_dim=state_dim,
        action_dim=action_dim,
        latent_dim=128,
        context_length=8,
        target_length=8,
        use_ema=True,
        ema_momentum=0.999,
    )
    
    summary = get_model_summary(model)
    print(f"✓ Model created:")
    for key, val in summary.items():
        print(f"  {key}: {val:,}")
    
    # Step 3: Setup training
    print("\n3. Setting up training...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"✓ Using device: {device}")
    
    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-5,
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=10,
    )
    
    # Loss function
    loss_fn = JEPALoss(
        use_vicreg=False,
        use_idm=False,
        prediction_weight=1.0,
    )
    
    # Trainer
    trainer = JEPATrainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        loss_fn=loss_fn,
        device=device,
        grad_clip_norm=1.0,
    )
    
    print("✓ Optimizer, scheduler, and loss configured")
    
    # Step 4: Show training loop structure
    print("\n4. Training loop structure:")
    print("""
    for epoch in range(num_epochs):
        # Training phase
        train_losses = trainer.train_epoch(train_loader)
        print(f"Epoch {epoch}: train_loss={train_losses['total']:.4f}")
        
        # Validation phase
        val_losses = trainer.validate(val_loader)
        print(f"Epoch {epoch}: val_loss={val_losses['total']:.4f}")
        
        # Update learning rate
        scheduler.step()
        
        # Checkpoint (optional)
        if val_loss < best_val_loss:
            torch.save(model.state_dict(), "best_model.pt")
    """)
    
    # Step 5: Test with dummy batch
    print("\n5. Testing forward pass with dummy batch...")
    B, K, M = 4, 8, 8
    
    # Create dummy batch (same format as real data)
    dummy_batch = JEPATrajectoryBatch(
        context_states=torch.randn(B, K, state_dim),
        context_actions=torch.randn(B, K, action_dim),
        target_states=torch.randn(B, M, state_dim),
        target_actions=torch.randn(B, M, action_dim),
        episode_indices=torch.randint(0, 5, (B,)),
    )
    
    # Training step
    model.train()
    train_losses = trainer.train_step(dummy_batch)
    print(f"✓ Training step successful")
    print(f"  Loss: {train_losses['total']:.4f}")
    
    # Validation step
    model.eval()
    val_losses = trainer.val_step(dummy_batch)
    print(f"✓ Validation step successful")
    print(f"  Val loss: {val_losses['total']:.4f}")
    
    print("\n" + "="*70)
    print("✓ Setup complete! Ready to train.")
    print("="*70 + "\n")
    
    return trainer, model, data_module


if __name__ == "__main__":
    # Run example setup
    trainer, model, data_module = example_complete_training_setup()
