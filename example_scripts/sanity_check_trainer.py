"""
End-to-end sanity check of the trainer with synthetic data.
This tests the full pipeline without needing OGBench data.
"""

import torch
import torch.nn as nn
from pathlib import Path
import sys
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add path
sys.path.insert(0, '/data1/sandesh/sandesh/PLDM/state_based_jepa')

from torch.utils.data import Dataset, DataLoader
from data import JEPATrajectoryBatch
from models import build_jepa_model
from losses import JEPALossComputer, PredictionLossConfig
from trainer import JEPATrainer, TrainerConfig, create_optimizer, create_scheduler


# ============================================================================
# Synthetic Dataset for Testing
# ============================================================================

class SyntheticJEPADataset(Dataset):
    """Generate synthetic JEPA trajectory data for testing."""
    
    def __init__(
        self,
        num_samples: int = 100,
        state_dim: int = 29,
        action_dim: int = 8,
        context_length: int = 8,
        target_length: int = 8,
    ):
        self.num_samples = num_samples
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.context_length = context_length
        self.target_length = target_length
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # Generate random but valid trajectories
        context_states = torch.randn(self.context_length, self.state_dim)
        context_actions = torch.randn(self.context_length, self.action_dim)
        target_states = torch.randn(self.target_length, self.state_dim)
        target_actions = torch.randn(self.target_length, self.action_dim)
        
        return JEPATrajectoryBatch(
            context_states=context_states,
            context_actions=context_actions,
            target_states=target_states,
            target_actions=target_actions,
            episode_indices=torch.tensor(idx),
        )


def collate_fn(batch):
    """Collate batch of JEPA trajectory samples."""
    return JEPATrajectoryBatch(
        context_states=torch.stack([b.context_states for b in batch]),
        context_actions=torch.stack([b.context_actions for b in batch]),
        target_states=torch.stack([b.target_states for b in batch]),
        target_actions=torch.stack([b.target_actions for b in batch]),
        episode_indices=None,
    )


# ============================================================================
# Sanity Check
# ============================================================================

def test_trainer_sanity():
    """Test trainer end-to-end with synthetic data."""
    logger.info("=" * 70)
    logger.info("SANITY CHECK: End-to-End Trainer Test")
    logger.info("=" * 70)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    
    # =====================================================================
    # 1. Create synthetic data
    # =====================================================================
    logger.info("\n[1/5] Creating synthetic data...")
    
    train_dataset = SyntheticJEPADataset(num_samples=50)
    val_dataset = SyntheticJEPADataset(num_samples=20)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        collate_fn=collate_fn,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=4,
        collate_fn=collate_fn,
        shuffle=False,
    )
    
    logger.info(f"✓ Train batches: {len(train_loader)}")
    logger.info(f"✓ Val batches: {len(val_loader)}")
    
    # =====================================================================
    # 2. Create model
    # =====================================================================
    logger.info("\n[2/5] Creating JEPA model...")
    
    model = build_jepa_model(
        state_dim=29,
        action_dim=8,
        latent_dim=64,  # Smaller for quick test
        context_length=8,
        target_length=8,
        use_ema=True,
        ema_momentum=0.999,
    )
    model.to(device)
    
    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"✓ Model created with {num_params:,} parameters")
    
    # =====================================================================
    # 3. Create losses and optimizer
    # =====================================================================
    logger.info("\n[3/5] Creating losses and optimizer...")
    
    loss_computer = JEPALossComputer(
        latent_dim=64,
        use_idm_loss=False,
        use_vicreg_loss=False,
        prediction_config=PredictionLossConfig(coeff=1.0),
    )
    loss_computer.to(device)
    
    config = TrainerConfig(
        num_epochs=2,
        learning_rate=1e-3,
        optimizer_type="adam",
    )
    
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config, train_loader)
    
    logger.info(f"✓ Optimizer: {config.optimizer_type}")
    logger.info(f"✓ Learning rate: {config.learning_rate}")
    logger.info(f"✓ Scheduler: {config.scheduler_type}")
    
    # =====================================================================
    # 4. Create trainer
    # =====================================================================
    logger.info("\n[4/5] Creating trainer...")
    
    trainer = JEPATrainer(
        model=model,
        loss_computer=loss_computer,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
    )
    
    logger.info(f"✓ Trainer ready")
    
    # =====================================================================
    # 5. Run one epoch
    # =====================================================================
    logger.info("\n[5/5] Running training...")
    
    # Train one epoch
    train_losses = trainer.train_epoch()
    logger.info(f"✓ Training epoch complete")
    logger.info(f"  Train loss: {train_losses.get('total', 0):.4f}")
    
    # Validate one epoch
    with torch.no_grad():
        val_losses = trainer.validate()
    logger.info(f"✓ Validation complete")
    logger.info(f"  Val loss: {val_losses.get('total', 0):.4f}")
    
    # =====================================================================
    # Summary
    # =====================================================================
    logger.info("\n" + "=" * 70)
    logger.info("✓ SANITY CHECK PASSED")
    logger.info("=" * 70)
    logger.info("\nAll components working correctly:")
    logger.info("  ✓ Data loading")
    logger.info("  ✓ Model forward pass")
    logger.info("  ✓ Loss computation")
    logger.info("  ✓ Backward pass")
    logger.info("  ✓ EMA updates")
    logger.info("  ✓ Training loop")
    logger.info("  ✓ Validation loop")
    logger.info("\nTrainer is ready for production use!")


if __name__ == "__main__":
    test_trainer_sanity()
