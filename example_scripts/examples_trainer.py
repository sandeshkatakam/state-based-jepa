"""
Examples of using the JEPA trainer for different scenarios.

Run any of these examples:
    python -c "from examples_trainer import *; quick_start()"
    python -c "from examples_trainer import *; full_training()"
    python -c "from examples_trainer import *; with_auxiliary_losses()"
"""

import logging
from trainer import TrainerConfig, create_trainer, JEPATrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ============================================================================
# Example 1: Quick Start (10 minute demo)
# ============================================================================

def quick_start():
    """
    Quick start: Train for 2 epochs with minimal overhead.
    Good for testing pipeline, ~10 minutes.
    """
    logger.info("=" * 70)
    logger.info("EXAMPLE 1: Quick Start (2 epochs)")
    logger.info("=" * 70)
    
    config = TrainerConfig(
        # Model
        state_dim=29,
        action_dim=8,
        latent_dim=128,
        context_length=8,
        target_length=8,
        
        # Data
        train_batch_size=64,  # Larger batch for faster training
        val_batch_size=128,
        num_workers=4,
        
        # Optimization
        optimizer_type="adam",
        learning_rate=1e-3,
        
        # Training
        num_epochs=2,  # Just 2 epochs
        val_interval=1,  # Validate every epoch
        log_interval=5,
        
        # Loss (only prediction loss)
        use_prediction_loss=True,
        use_idm_loss=False,
        use_vicreg_loss=False,
    )
    
    logger.info(f"Config: {config.num_epochs} epochs, "
                f"batch_size={config.train_batch_size}, "
                f"lr={config.learning_rate}")
    
    # Create and run trainer
    trainer = create_trainer(config)
    trainer.train()
    
    logger.info("✓ Quick start complete!")
    return trainer


# ============================================================================
# Example 2: Full Production Training (overnight)
# ============================================================================

def full_training():
    """
    Full production training: 200 epochs with all bells and whistles.
    Good for getting best results, ~8-12 hours on single GPU.
    """
    logger.info("=" * 70)
    logger.info("EXAMPLE 2: Full Production Training (200 epochs)")
    logger.info("=" * 70)
    
    config = TrainerConfig(
        # Model
        state_dim=29,
        action_dim=8,
        latent_dim=256,  # Larger latent space
        context_length=8,
        target_length=8,
        use_ema=True,
        ema_momentum=0.999,
        
        # Data
        train_batch_size=32,  # Smaller batch, more gradient steps
        val_batch_size=64,
        num_workers=4,
        train_ratio=0.8,
        
        # Optimization
        optimizer_type="adam",
        learning_rate=1e-3,
        weight_decay=1e-5,
        
        # Scheduler
        scheduler_type="cosine",
        warmup_epochs=20,  # 10% of 200 epochs
        
        # Training
        num_epochs=200,
        val_interval=2,  # Validate every 2 epochs
        log_interval=10,
        gradient_clip=1.0,
        
        # Loss (prediction loss only for stability)
        use_prediction_loss=True,
        prediction_loss_weight=1.0,
        use_idm_loss=False,
        use_vicreg_loss=False,
    )
    
    logger.info(f"Config:")
    logger.info(f"  Model: latent_dim={config.latent_dim}, "
                f"ema_momentum={config.ema_momentum}")
    logger.info(f"  Data: batch_size={config.train_batch_size}, "
                f"num_workers={config.num_workers}")
    logger.info(f"  Optimization: optimizer={config.optimizer_type}, "
                f"lr={config.learning_rate}, warmup={config.warmup_epochs} epochs")
    logger.info(f"  Training: {config.num_epochs} epochs, "
                f"val_interval={config.val_interval}")
    
    # Create and run trainer
    trainer = create_trainer(config)
    trainer.train()
    
    logger.info("✓ Full training complete!")
    return trainer


# ============================================================================
# Example 3: With Auxiliary Losses
# ============================================================================

def with_auxiliary_losses():
    """
    Training with auxiliary losses for richer learning signal.
    Trade-off: Slower, but potentially better representations.
    ~12-16 hours for 200 epochs.
    """
    logger.info("=" * 70)
    logger.info("EXAMPLE 3: With Auxiliary Losses (IDM + VICReg)")
    logger.info("=" * 70)
    
    config = TrainerConfig(
        # Model
        state_dim=29,
        action_dim=8,
        latent_dim=128,
        context_length=8,
        target_length=8,
        
        # Data
        train_batch_size=32,
        val_batch_size=64,
        num_workers=4,
        
        # Optimization
        optimizer_type="adam",
        learning_rate=5e-4,  # Slightly lower for stability
        weight_decay=1e-5,
        
        # Scheduler
        scheduler_type="cosine",
        warmup_epochs=15,
        
        # Training
        num_epochs=150,
        val_interval=2,
        log_interval=10,
        
        # Loss (with auxiliary losses)
        use_prediction_loss=True,
        prediction_loss_weight=1.0,
        
        use_idm_loss=True,
        idm_loss_weight=0.5,  # 50% of prediction loss weight
        
        use_vicreg_loss=True,
        vicreg_loss_weight=0.1,  # 10% of prediction loss weight
    )
    
    logger.info(f"Config:")
    logger.info(f"  Losses:")
    logger.info(f"    - Prediction: weight={config.prediction_loss_weight} (MAIN)")
    logger.info(f"    - IDM: weight={config.idm_loss_weight} (auxiliary)")
    logger.info(f"    - VICReg: weight={config.vicreg_loss_weight} (regularization)")
    logger.info(f"  Total loss = {config.prediction_loss_weight}*L_pred + "
                f"{config.idm_loss_weight}*L_idm + {config.vicreg_loss_weight}*L_vicreg")
    
    # Create and run trainer
    trainer = create_trainer(config)
    trainer.train()
    
    logger.info("✓ Training with auxiliary losses complete!")
    return trainer


# ============================================================================
# Example 4: Custom Configuration Exploration
# ============================================================================

def explore_hyperparameters():
    """
    Explore different hyperparameter settings.
    Run multiple quick experiments to find good settings.
    """
    logger.info("=" * 70)
    logger.info("EXAMPLE 4: Hyperparameter Exploration")
    logger.info("=" * 70)
    
    # Grid of learning rates to try
    learning_rates = [1e-4, 5e-4, 1e-3, 5e-3]
    latent_dims = [64, 128, 256]
    
    results = {}
    
    for lr in learning_rates[:1]:  # Only try first LR for quick demo
        for latent_dim in latent_dims[:1]:  # Only try first dim for quick demo
            logger.info(f"\nTrying lr={lr}, latent_dim={latent_dim}")
            
            config = TrainerConfig(
                num_epochs=5,  # Short runs for exploration
                latent_dim=latent_dim,
                learning_rate=lr,
                train_batch_size=32,
            )
            
            trainer = create_trainer(config)
            trainer.train()
            
            results[(lr, latent_dim)] = trainer.best_val_loss
            logger.info(f"✓ Best val loss: {trainer.best_val_loss:.4f}")
    
    # Summary
    logger.info("\n" + "=" * 70)
    logger.info("EXPLORATION RESULTS")
    logger.info("=" * 70)
    best_config = min(results.items(), key=lambda x: x[1][1])
    logger.info(f"Best config: lr={best_config[0][0]}, "
                f"latent_dim={best_config[0][1]}")
    logger.info(f"Best val loss: {best_config[1]:.4f}")


# ============================================================================
# Example 5: Resume from Checkpoint
# ============================================================================

def resume_from_checkpoint(checkpoint_path: str):
    """
    Resume training from a saved checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        
    Example:
        resume_from_checkpoint("checkpoints/checkpoint_epoch050_best.pt")
    """
    logger.info("=" * 70)
    logger.info(f"EXAMPLE 5: Resume from Checkpoint")
    logger.info(f"Checkpoint: {checkpoint_path}")
    logger.info("=" * 70)
    
    # Create trainer with default config
    config = TrainerConfig(
        num_epochs=100,  # Continue for 100 more epochs
        learning_rate=1e-3,
    )
    
    trainer = create_trainer(config)
    
    # Load checkpoint (this updates epoch counter, optimizer state, etc.)
    trainer.load_checkpoint(checkpoint_path)
    logger.info(f"✓ Loaded checkpoint, resuming from epoch {trainer.current_epoch}")
    
    # Continue training
    trainer.train()
    
    logger.info("✓ Resume training complete!")
    return trainer


# ============================================================================
# Example 6: Memory-Constrained Training (Low GPU Memory)
# ============================================================================

def low_memory_training():
    """
    Configuration for GPUs with limited memory (e.g., 8GB VRAM).
    Trade-off: Slower but fits in memory.
    """
    logger.info("=" * 70)
    logger.info("EXAMPLE 6: Low Memory Training (8GB GPU)")
    logger.info("=" * 70)
    
    config = TrainerConfig(
        # Model: smaller to save memory
        latent_dim=64,  # Reduced from 128
        
        # Data: smaller batches
        train_batch_size=8,   # Reduced from 32
        val_batch_size=16,    # Reduced from 64
        num_workers=2,        # Fewer workers
        
        # Optimization
        learning_rate=1e-3,
        
        # Training
        num_epochs=100,
        gradient_clip=1.0,    # Important for stability with small batches
    )
    
    logger.info(f"Config:")
    logger.info(f"  Model: latent_dim={config.latent_dim} (small)")
    logger.info(f"  Data: batch_size={config.train_batch_size} (tiny)")
    logger.info(f"  Gradient clipping: {config.gradient_clip}")
    logger.info(f"  Estimated VRAM: ~4-5 GB")
    
    trainer = create_trainer(config)
    trainer.train()
    
    logger.info("✓ Low-memory training complete!")
    return trainer


# ============================================================================
# Example 7: High-Performance Training (Multi-GPU / Large Memory)
# ============================================================================

def high_performance_training():
    """
    Configuration for high-performance setups with large GPU memory.
    Maximizes data throughput and gradient steps.
    """
    logger.info("=" * 70)
    logger.info("EXAMPLE 7: High-Performance Training (48GB+ GPU)")
    logger.info("=" * 70)
    
    config = TrainerConfig(
        # Model: larger for better capacity
        latent_dim=512,  # Large latent space
        
        # Data: large batches for better statistics
        train_batch_size=256,  # Very large batch
        val_batch_size=512,
        num_workers=8,
        
        # Optimization: can use higher LR with large batch
        optimizer_type="adam",
        learning_rate=5e-3,  # Higher LR, larger batch
        weight_decay=1e-6,
        
        # Scheduler
        warmup_epochs=10,
        
        # Training
        num_epochs=300,
        gradient_clip=1.0,
    )
    
    logger.info(f"Config:")
    logger.info(f"  Model: latent_dim={config.latent_dim} (large)")
    logger.info(f"  Data: batch_size={config.train_batch_size} (very large)")
    logger.info(f"  Optimization: lr={config.learning_rate} (high, scaled for batch)")
    logger.info(f"  Estimated VRAM: ~40-45 GB")
    logger.info(f"  Expected training time: ~6-8 hours for 300 epochs")
    
    trainer = create_trainer(config)
    trainer.train()
    
    logger.info("✓ High-performance training complete!")
    return trainer


# ============================================================================
# Quick Reference
# ============================================================================

if __name__ == "__main__":
    print("""
    JEPA Trainer Examples
    ====================
    
    Quick Start:
        python -c "from examples_trainer import quick_start; quick_start()"
    
    Full Production Training:
        python -c "from examples_trainer import full_training; full_training()"
    
    With Auxiliary Losses:
        python -c "from examples_trainer import with_auxiliary_losses; with_auxiliary_losses()"
    
    Hyperparameter Exploration:
        python -c "from examples_trainer import explore_hyperparameters; explore_hyperparameters()"
    
    Resume from Checkpoint:
        python -c "from examples_trainer import resume_from_checkpoint; resume_from_checkpoint('checkpoints/checkpoint_epoch050_best.pt')"
    
    Low Memory (8GB GPU):
        python -c "from examples_trainer import low_memory_training; low_memory_training()"
    
    High Performance (48GB+ GPU):
        python -c "from examples_trainer import high_performance_training; high_performance_training()"
    """)
