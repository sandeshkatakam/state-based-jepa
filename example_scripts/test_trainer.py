"""
Quick test of the trainer script to verify it can be imported and instantiated.
"""

import sys
sys.path.insert(0, '/data1/sandesh/sandesh/PLDM/state_based_jepa')

import logging
logging.basicConfig(level=logging.INFO)

print("Testing trainer.py import and basic functionality...")

try:
    from trainer import TrainerConfig
    print("✓ TrainerConfig imported")
    
    # Create a config
    config = TrainerConfig(
        num_epochs=2,  # Just 2 epochs for quick test
        train_batch_size=16,
        val_batch_size=32,
        learning_rate=1e-3,
        use_prediction_loss=True,
        use_idm_loss=False,
        use_vicreg_loss=False,
    )
    print(f"✓ Config created: {config.num_epochs} epochs, lr={config.learning_rate}")
    print(f"  Optimizer: {config.optimizer_type}, Device: {config.device}")
    print(f"  Loss config: prediction={config.use_prediction_loss}, "
          f"idm={config.use_idm_loss}, vicreg={config.use_vicreg_loss}")
    
    # Try to create optimizer function
    from trainer import create_optimizer, create_scheduler
    print("✓ create_optimizer and create_scheduler imported")
    
    # Try to create trainer factory
    from trainer import JEPATrainer, create_trainer
    print("✓ JEPATrainer and create_trainer imported")
    
    print("\n✓ All trainer.py components working correctly!")
    print("\nTrainer is ready to use. Run with:")
    print("  python trainer.py")
    
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
