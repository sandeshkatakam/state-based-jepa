"""
Training script for JEPA dynamics model on ant-maze navigation.

Integrates:
- Data loader (data.py)
- JEPA model (models.py)
- Loss functions (losses.py)
- Optimizer and learning rate scheduler
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import logging
import math
from typing import Dict, Optional, Tuple
import json
from pathlib import Path
from dataclasses import dataclass, asdict
import time

# Try to import wandb
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

# Try to import tqdm, fall back to simple progress printing
try:
    from tqdm import tqdm
except ImportError:
    # Fallback: simple progress wrapper
    class tqdm:
        def __init__(self, iterable, **kwargs):
            self.iterable = iterable
            self.desc = kwargs.get('desc', '')
            self.disable = kwargs.get('disable', False)
            self.postfix = {}
        
        def __iter__(self):
            return iter(self.iterable)
        
        def __next__(self):
            return next(self.iterable)
        
        def set_postfix(self, values):
            self.postfix = values
            if not self.disable:
                print(f"{self.desc}: {values}")

from data import AntMazeJEPADataModule, JEPATrajectoryBatch
from models import JEPAModel, JEPAConfig, build_jepa_model
from losses import (
    PredictionLoss, PredictionLossConfig,
    IDMLoss, IDMLossConfig,
    VICRegLoss, VICRegLossConfig,
    JEPALossComputer,
)

logger = logging.getLogger(__name__)


# ============================================================================
# Training Configuration
# ============================================================================

@dataclass
class TrainerConfig:
    """Configuration for training."""
    
    # Model
    state_dim: int = 29
    action_dim: int = 8
    latent_dim: int = 128
    context_length: int = 8
    target_length: int = 8
    use_ema: bool = True
    ema_momentum: float = 0.999
    
    # Data
    env_name: str = "antmaze-large-navigate-v0"
    data_dir: str = "./data"
    train_batch_size: int = 128
    val_batch_size: int = 256
    num_workers: int = 4
    train_ratio: float = 0.8
    
    # Loss
    use_prediction_loss: bool = True
    prediction_loss_weight: float = 1.0
    use_idm_loss: bool = False
    idm_loss_weight: float = 0.5
    use_vicreg_loss: bool = False
    vicreg_loss_weight: float = 0.1
    
    # Optimization
    optimizer_type: str = "adam"  # "adam" or "lars"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    momentum: float = 0.9
    
    # Scheduler
    scheduler_type: str = "cosine"  # "cosine" or "constant"
    warmup_epochs: int = 5
    warmup_steps: int = 1000  # Warmup steps for learning rate
    
    # Training
    num_epochs: int = 100
    gradient_clip: float = 1.0
    clip_grad_norm: float = 1.0  # Gradient clipping threshold
    log_interval: int = 10
    val_interval: int = 2
    log_grad_norm: bool = True  # Log gradient norms
    checkpoint_dir: str = "./checkpoints"
    
    # Weights & Biases
    use_wandb: bool = True
    wandb_project: str = "jepa-antmaze"
    wandb_entity: Optional[str] = None
    wandb_run_name: Optional[str] = None
    
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================================
# Trainer Class
# ============================================================================

class JEPATrainer:
    """Trainer for JEPA dynamics model."""
    
    def __init__(
        self,
        model: JEPAModel,
        loss_computer: JEPALossComputer,
        train_loader,
        val_loader,
        optimizer: optim.Optimizer,
        scheduler,
        config: TrainerConfig,
    ):
        """
        Args:
            model: JEPAModel instance
            loss_computer: JEPALossComputer instance
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            optimizer: PyTorch optimizer
            scheduler: Learning rate scheduler
            config: TrainerConfig
        """
        self.model = model
        self.loss_computer = loss_computer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        
        self.device = torch.device(config.device)
        self.model.to(self.device)
        self.loss_computer.to(self.device)
        
        # Initialize Weights & Biases if enabled
        self.use_wandb = HAS_WANDB and config.use_wandb
        if self.use_wandb:
            wandb.init(
                project=config.wandb_project,
                entity=config.wandb_entity,
                name=config.wandb_run_name,
                config=asdict(config),
            )
            logger.info("Weights & Biases initialized")
        
        # Tracking
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.train_losses = []
        self.val_losses = []
    
    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Returns:
            Dictionary with loss metrics
        """
        self.model.train()
        self.loss_computer.train()
        
        epoch_losses = {
            "total": [],
            "prediction": [],
        }
        
        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {self.current_epoch}",
            disable=False,
        )
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move batch to device
            batch = self._move_batch_to_device(batch)
            
            # Forward pass
            jepa_output = self.model(
                batch.context_states,
                batch.context_actions,
                batch.target_states,
                batch.target_actions,
            )
            
            # Compute losses
            loss_dict = self.loss_computer(
                target_latent_pred=jepa_output.target_latent_pred,
                target_latent_true=jepa_output.target_latent_true,
                context_latents=jepa_output.context_latent,
                context_actions=batch.context_actions,
                target_actions=batch.target_actions,
            )
            
            total_loss = loss_dict["total_loss"]
            
            # Backward pass
            self.optimizer.zero_grad()
            total_loss.backward()
            
            # ===== Gradient Monitoring =====
            grad_norm = 0.0
            for p in self.model.parameters():
                if p.grad is not None:
                    grad_norm += (p.grad.data ** 2).sum().item()
            grad_norm = grad_norm ** 0.5
            
            # Log warning if gradients are too small or too large
            if grad_norm < 1e-6:
                logger.warning(f"⚠️  Vanishing gradients detected! grad_norm={grad_norm:.2e}")
            elif grad_norm > 1e3:
                logger.warning(f"⚠️  Exploding gradients detected! grad_norm={grad_norm:.2e}")
            # ================================
            
            # Gradient clipping
            if self.config.clip_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    list(self.model.parameters()) + list(self.loss_computer.parameters()),
                    max_norm=self.config.clip_grad_norm,
                )
            
            self.optimizer.step()
            
            # Update EMA
            self.model.update_ema()
            
            # Increment step counter BEFORE scheduler step
            self.global_step += 1
            
            # Update learning rate (step-based scheduler)
            self.scheduler.step()
            
            # Track losses
            total_loss_val = total_loss.item() if torch.is_tensor(total_loss) else float(total_loss)
            epoch_losses["total"].append(total_loss_val)
            
            if "losses/prediction" in loss_dict["loss_dict"]:
                pred_loss = loss_dict["loss_dict"]["losses/prediction"]
                pred_loss_val = pred_loss.item() if torch.is_tensor(pred_loss) else float(pred_loss)
                epoch_losses["prediction"].append(pred_loss_val)
            
            # Log progress
            if (batch_idx + 1) % self.config.log_interval == 0:
                avg_loss = sum(epoch_losses["total"][-self.config.log_interval:]) / min(
                    self.config.log_interval, len(epoch_losses["total"])
                )
                progress_bar.set_postfix({"loss": f"{avg_loss:.4f}", "grad_norm": f"{grad_norm:.2e}"})
                
                # Log to wandb with detailed loss breakdown
                if self.use_wandb:
                    log_dict = {
                        "train/total_loss": avg_loss,
                        "train/lr": self.optimizer.param_groups[0]["lr"],
                        "train/grad_norm": grad_norm,
                        "global_step": self.global_step,
                    }
                    
                    # Log individual losses from loss_dict
                    if "loss_dict" in loss_dict:
                        for loss_name, loss_value in loss_dict["loss_dict"].items():
                            if torch.is_tensor(loss_value):
                                loss_value = loss_value.item()
                            # Convert to float if needed
                            loss_value = float(loss_value) if not isinstance(loss_value, float) else loss_value
                            log_dict[f"train/{loss_name}"] = loss_value
                    
                    wandb.log(log_dict, step=self.global_step)
        
        # Average losses for epoch
        avg_losses = {k: sum(v) / len(v) for k, v in epoch_losses.items() if v}
        return avg_losses
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Validate on validation set.
        
        Returns:
            Dictionary with validation loss metrics
        """
        self.model.eval()
        self.loss_computer.eval()
        
        val_losses = {
            "total": [],
            "prediction": [],
        }
        
        # Track all loss components
        all_loss_components = {}
        
        progress_bar = tqdm(
            self.val_loader,
            desc="Validation",
            disable=False,
        )
        
        for batch in progress_bar:
            batch = self._move_batch_to_device(batch)
            
            # Forward pass
            jepa_output = self.model(
                batch.context_states,
                batch.context_actions,
                batch.target_states,
                batch.target_actions,
            )
            
            # Compute losses
            loss_dict = self.loss_computer(
                target_latent_pred=jepa_output.target_latent_pred,
                target_latent_true=jepa_output.target_latent_true,
                context_latents=jepa_output.context_latent,
                context_actions=batch.context_actions,
                target_actions=batch.target_actions,
            )
            
            val_losses["total"].append(loss_dict["total_loss"].item())
            if "losses/prediction" in loss_dict["loss_dict"]:
                pred_loss = loss_dict["loss_dict"]["losses/prediction"]
                pred_loss_val = pred_loss.item() if torch.is_tensor(pred_loss) else float(pred_loss)
                val_losses["prediction"].append(pred_loss_val)
            
            # Track individual loss components
            if "loss_dict" in loss_dict:
                for loss_name, loss_value in loss_dict["loss_dict"].items():
                    if torch.is_tensor(loss_value):
                        loss_value = loss_value.item()
                    loss_value = float(loss_value) if not isinstance(loss_value, float) else loss_value
                    
                    if loss_name not in all_loss_components:
                        all_loss_components[loss_name] = []
                    all_loss_components[loss_name].append(loss_value)
        
        # Average losses
        avg_losses = {k: sum(v) / len(v) for k, v in val_losses.items() if v}
        
        # Average loss components
        for loss_name, values in all_loss_components.items():
            avg_losses[loss_name] = sum(values) / len(values)
        
        return avg_losses
    
    def _move_batch_to_device(self, batch: JEPATrajectoryBatch) -> JEPATrajectoryBatch:
        """Move batch tensors to device."""
        return JEPATrajectoryBatch(
            context_states=batch.context_states.to(self.device),
            context_actions=batch.context_actions.to(self.device),
            target_states=batch.target_states.to(self.device),
            target_actions=batch.target_actions.to(self.device),
            episode_indices=batch.episode_indices.to(self.device) if batch.episode_indices is not None else None,
        )
    
    def save_checkpoint(self, path: str, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "config": asdict(self.config),
            "best_val_loss": self.best_val_loss,
        }
        
        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint to {path}")
        
        if is_best:
            best_path = path.replace(".pt", "_best.pt")
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best checkpoint to {best_path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        self.current_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint["best_val_loss"]
        
        logger.info(f"Loaded checkpoint from {path}")
    
    def train(self):
        """Run full training loop."""
        checkpoint_dir = Path(self.config.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Starting training for {self.config.num_epochs} epochs")
        logger.info(f"Device: {self.device}")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        if self.use_wandb:
            logger.info(f"Weights & Biases run: {wandb.run.url}")
        
        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch
            
            # Training
            train_losses = self.train_epoch()
            logger.info(f"Epoch {epoch} train losses: {train_losses}")
            
            # Log epoch-level metrics to wandb
            if self.use_wandb:
                wandb.log({
                    f"train/{k}": v for k, v in train_losses.items()
                }, step=epoch)
            
            # Validation
            if (epoch + 1) % self.config.val_interval == 0:
                val_losses = self.validate()
                logger.info(f"Epoch {epoch} val losses: {val_losses}")
                
                # Log validation metrics to wandb
                if self.use_wandb:
                    wandb.log({
                        f"val/{k}": v for k, v in val_losses.items()
                    }, step=epoch)
                
                # Checkpointing
                is_best = val_losses.get("total", float("inf")) < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_losses.get("total", float("inf"))
                
                checkpoint_path = checkpoint_dir / f"checkpoint_epoch{epoch:03d}.pt"
                self.save_checkpoint(str(checkpoint_path), is_best=is_best)
            
            # Update scheduler (for step-based schedules)
            if self.config.scheduler_type != "cosine":
                self.scheduler.step()
        
        logger.info("Training completed!")
        
        if self.use_wandb:
            wandb.finish()


# ============================================================================
# Factory functions
# ============================================================================

def create_optimizer(
    model: nn.Module,
    config: TrainerConfig,
) -> optim.Optimizer:
    """Create optimizer with explicit parameters."""
    params = list(model.parameters())
    
    if config.optimizer_type == "adam":
        optimizer = optim.Adam(
            params,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.999),  # Standard betas
            eps=1e-8,  # Standard eps value
        )
    elif config.optimizer_type == "lars":
        # Simplified LARS implementation
        from torch.optim import SGD
        optimizer = SGD(
            params,
            lr=config.learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    else:
        raise ValueError(f"Unknown optimizer: {config.optimizer_type}")
    
    logger.info(f"✓ Optimizer created: {config.optimizer_type} with lr={config.learning_rate}")
    return optimizer


def create_scheduler(
    optimizer: optim.Optimizer,
    config: TrainerConfig,
    train_loader,
):
    """Create learning rate scheduler with warmup support."""
    import math
    
    total_steps = config.num_epochs * len(train_loader)
    
    if config.scheduler_type == "cosine":
        # Cosine annealing with warmup
        def lr_lambda(step):
            if step < config.warmup_steps:
                # Warm up phase: linear increase from 0 to 1
                return float(step) / float(max(1, config.warmup_steps))
            else:
                # Cosine annealing phase
                progress = float(step - config.warmup_steps) / float(max(1, total_steps - config.warmup_steps))
                return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
        
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        logger.info(f"✓ Scheduler created: cosine with warmup_steps={config.warmup_steps}, total_steps={total_steps}")
        return scheduler
    
    elif config.scheduler_type == "constant":
        # No scheduling - constant learning rate
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        logger.info(f"✓ Scheduler created: constant learning rate")
        return scheduler
    else:
        raise ValueError(f"Unknown scheduler: {config.scheduler_type}")


def create_trainer(config: Optional[TrainerConfig] = None) -> JEPATrainer:
    """Create trainer with all components."""
    if config is None:
        config = TrainerConfig()
    
    logger.info("Creating JEPA trainer...")
    
    # Data
    logger.info("Loading data...")
    data_module = AntMazeJEPADataModule(
        env_name=config.env_name,
        cache_dir=config.data_dir,
        context_length=config.context_length,
        target_length=config.target_length,
        train_batch_size=config.train_batch_size,
        val_batch_size=config.val_batch_size,
        num_workers=config.num_workers,
        train_ratio=config.train_ratio,
    )
    data_module.setup()
    
    train_loader = data_module.get_train_dataloader()
    val_loader = data_module.get_val_dataloader()
    state_dim, action_dim = data_module.get_dimensions()
    
    logger.info(f"Data loaded: state_dim={state_dim}, action_dim={action_dim}")
    
    # Model
    logger.info("Creating JEPA model...")
    model = build_jepa_model(
        state_dim=state_dim,
        action_dim=action_dim,
        latent_dim=config.latent_dim,
        context_length=config.context_length,
        target_length=config.target_length,
        use_ema=config.use_ema,
        ema_momentum=config.ema_momentum,
    )
    
    # Loss
    logger.info("Creating loss functions...")
    loss_computer = JEPALossComputer(
        latent_dim=config.latent_dim,
        use_idm_loss=config.use_idm_loss,
        use_vicreg_loss=config.use_vicreg_loss,
        prediction_config=PredictionLossConfig(coeff=config.prediction_loss_weight),
        idm_config=IDMLossConfig(
            coeff=config.idm_loss_weight,
            action_dim=action_dim,
        ) if config.use_idm_loss else None,
        vicreg_config=VICRegLossConfig(
            coeff=config.vicreg_loss_weight,
        ) if config.use_vicreg_loss else None,
    )
    
    # Optimizer and scheduler
    logger.info("Creating optimizer and scheduler...")
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config, train_loader)
    
    # Trainer
    trainer = JEPATrainer(
        model=model,
        loss_computer=loss_computer,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
    )
    
    return trainer


# ============================================================================
# Main entry point
# ============================================================================

def main():
    """Main training entry point."""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    
    # Create config
    config = TrainerConfig(
        num_epochs=100,
        train_batch_size=32,
        learning_rate=1e-3,
        use_prediction_loss=True,
        use_idm_loss=False,  # Disable IDM for now
        use_vicreg_loss=False,  # Disable VICReg for now
        use_wandb=True,  # Enable Weights & Biases logging
        wandb_project="jepa-antmaze",
        wandb_entity=None,  # Set to your wandb entity/username if needed
        wandb_run_name="jepa_dynamics_training",
    )
    
    # Create trainer
    trainer = create_trainer(config)
    
    # Train
    trainer.train()


if __name__ == "__main__":
    main()
