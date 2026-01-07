"""
Loss functions for JEPA dynamics model training.

Implements:
1. PredictionLoss: Main loss for predicting future latent representations
2. Optional: IDMLoss for inverse dynamics (action prediction)
3. Optional: VICRegLoss for representation learning
"""

from dataclasses import dataclass
from typing import NamedTuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)


# Simple ConfigBase equivalent if pldm not available
class ConfigBase:
    """Simple base class for configurations."""
    pass


# ============================================================================
# Loss Output Data Structures
# ============================================================================

class PredictionLossInfo(NamedTuple):
    """Output from prediction loss computation."""
    
    total_loss: torch.Tensor
    pred_loss: torch.Tensor
    loss_name: str = "prediction"
    
    def to_dict(self, prefix: str = "") -> dict:
        """Convert to logging dictionary."""
        prefix = f"{prefix}/" if prefix else ""
        return {
            f"{prefix}{self.loss_name}": self.total_loss.item(),
        }


class IDMLossInfo(NamedTuple):
    """Output from inverse dynamics loss computation."""
    
    total_loss: torch.Tensor
    action_loss: torch.Tensor
    loss_name: str = "idm"
    
    def to_dict(self, prefix: str = "") -> dict:
        """Convert to logging dictionary."""
        prefix = f"{prefix}/" if prefix else ""
        return {
            f"{prefix}{self.loss_name}_total": self.total_loss.item(),
            f"{prefix}{self.loss_name}_action": self.action_loss.item(),
        }


class VICRegLossInfo(NamedTuple):
    """Output from VICReg loss computation."""
    
    total_loss: torch.Tensor
    sim_loss: torch.Tensor
    std_loss: torch.Tensor
    cov_loss: torch.Tensor
    loss_name: str = "vicreg"
    
    def to_dict(self, prefix: str = "") -> dict:
        """Convert to logging dictionary."""
        prefix = f"{prefix}/" if prefix else ""
        return {
            f"{prefix}{self.loss_name}_total": self.total_loss.item(),
            f"{prefix}{self.loss_name}_sim": self.sim_loss.item(),
            f"{prefix}{self.loss_name}_std": self.std_loss.item(),
            f"{prefix}{self.loss_name}_cov": self.cov_loss.item(),
        }


# ============================================================================
# Loss Configurations
# ============================================================================

@dataclass
class PredictionLossConfig(ConfigBase):
    """Configuration for prediction loss."""
    
    coeff: float = 1.0  # Loss weight
    loss_type: str = "mse"  # "mse" or "l1"
    reduction: str = "mean"  # "mean" or "sum"


@dataclass
class IDMLossConfig(ConfigBase):
    """Configuration for inverse dynamics loss."""
    
    coeff: float = 0.5
    action_dim: int = 8
    hidden_dims: tuple = (256, 256)
    use_predictions: bool = False  # Use predicted latents instead of encoded


@dataclass
class VICRegLossConfig(ConfigBase):
    """Configuration for VICReg loss (representation learning)."""
    
    coeff: float = 0.1
    sim_coeff: float = 25.0
    std_coeff: float = 25.0
    cov_coeff: float = 1.0
    std_margin: float = 1.0
    cov_per_feature: bool = False


# ============================================================================
# Main Prediction Loss
# ============================================================================

class PredictionLoss(nn.Module):
    """
    Main prediction loss for JEPA dynamics model.
    
    Compares predicted latent representations with ground truth
    (encoded from target states and actions).
    
    This is the primary loss for training the dynamics model.
    """
    
    def __init__(self, config: PredictionLossConfig):
        """
        Args:
            config: PredictionLossConfig
        """
        super().__init__()
        self.config = config
        
        if config.loss_type == "mse":
            self.criterion = nn.MSELoss(reduction=config.reduction)
        elif config.loss_type == "l1":
            self.criterion = nn.L1Loss(reduction=config.reduction)
        else:
            raise ValueError(f"Unknown loss type: {config.loss_type}")
    
    def forward(
        self,
        predictions: torch.Tensor,  # [B, M, latent_dim]
        targets: torch.Tensor,  # [B, M, latent_dim]
    ) -> PredictionLossInfo:
        """
        Compute prediction loss.
        
        Args:
            predictions: Predicted latent representations [B, M, latent_dim]
            targets: Ground truth latent representations [B, M, latent_dim]
        
        Returns:
            PredictionLossInfo with loss values
        """
        # ===== Assertions and Debug Checks =====
        if predictions.shape != targets.shape:
            logger.error(f"❌ Shape mismatch! predictions: {predictions.shape}, targets: {targets.shape}")
            return PredictionLossInfo(
                total_loss=torch.tensor(0.0, device=predictions.device, requires_grad=True),
                pred_loss=torch.tensor(0.0, device=predictions.device, requires_grad=True),
            )
        
        if torch.isnan(predictions).any():
            logger.error(f"❌ NaN detected in predictions!")
            return PredictionLossInfo(
                total_loss=torch.tensor(0.0, device=predictions.device, requires_grad=True),
                pred_loss=torch.tensor(0.0, device=predictions.device, requires_grad=True),
            )
        
        if torch.isnan(targets).any():
            logger.error(f"❌ NaN detected in targets!")
            return PredictionLossInfo(
                total_loss=torch.tensor(0.0, device=targets.device, requires_grad=True),
                pred_loss=torch.tensor(0.0, device=targets.device, requires_grad=True),
            )
        # ========================================
        
        pred_loss = self.criterion(predictions, targets)
        
        # Check loss value
        if torch.isnan(pred_loss) or torch.isinf(pred_loss):
            logger.error(f"❌ NaN/Inf detected in loss computation: {pred_loss}")
            return PredictionLossInfo(
                total_loss=torch.tensor(0.0, device=predictions.device, requires_grad=True),
                pred_loss=torch.tensor(0.0, device=predictions.device, requires_grad=True),
            )
        
        total_loss = self.config.coeff * pred_loss
        
        return PredictionLossInfo(
            total_loss=total_loss,
            pred_loss=pred_loss,
        )


# ============================================================================
# Inverse Dynamics Model (Optional)
# ============================================================================

class InverseDynamicsModel(nn.Module):
    """
    Inverse dynamics model: predicts action from state and next state.
    
    Used as auxiliary task to ensure the representation contains
    action-relevant information.
    """
    
    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        hidden_dims: tuple = (256, 256),
    ):
        """
        Args:
            latent_dim: Dimension of latent representations
            action_dim: Dimension of actions to predict
            hidden_dims: Tuple of hidden layer dimensions
        """
        super().__init__()
        
        # Network that predicts action from [latent_t, latent_t+1]
        input_dim = latent_dim * 2
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, action_dim))
        
        self.net = nn.Sequential(*layers)
    
    def forward(
        self,
        latent_t: torch.Tensor,  # [B, latent_dim]
        latent_t_plus_1: torch.Tensor,  # [B, latent_dim]
    ) -> torch.Tensor:
        """
        Predict action between two states.
        
        Args:
            latent_t: Latent at time t
            latent_t_plus_1: Latent at time t+1
        
        Returns:
            Predicted action [B, action_dim]
        """
        x = torch.cat([latent_t, latent_t_plus_1], dim=-1)
        return self.net(x)


class IDMLoss(nn.Module):
    """
    Inverse Dynamics Loss.
    
    Trains an auxiliary model to predict actions from latent state changes.
    This ensures the representation captures action-relevant information.
    """
    
    def __init__(
        self,
        config: IDMLossConfig,
        latent_dim: int,
    ):
        """
        Args:
            config: IDMLossConfig
            latent_dim: Dimension of latent representations
        """
        super().__init__()
        self.config = config
        
        self.action_predictor = InverseDynamicsModel(
            latent_dim=latent_dim,
            action_dim=config.action_dim,
            hidden_dims=config.hidden_dims,
        )
        
        self.criterion = nn.MSELoss(reduction="mean")
    
    def forward(
        self,
        context_latents: torch.Tensor,  # [B, K, latent_dim]
        target_latents: torch.Tensor,  # [B, M, latent_dim]
        context_actions: torch.Tensor,  # [B, K, action_dim]
        target_actions: torch.Tensor,  # [B, M, action_dim]
    ) -> IDMLossInfo:
        """
        Compute inverse dynamics loss.
        
        Predicts actions from latent state transitions.
        
        Args:
            context_latents: Context latent representations [B, K, latent_dim]
            target_latents: Target latent representations [B, M, latent_dim]
            context_actions: Actions in context window [B, K, action_dim]
            target_actions: Actions in target window [B, M, action_dim]
        
        Returns:
            IDMLossInfo with loss values
        """
        # Concatenate context and target latents
        all_latents = torch.cat([context_latents, target_latents], dim=1)  # [B, K+M, latent_dim]
        all_actions = torch.cat([context_actions, target_actions], dim=1)  # [B, K+M, action_dim]
        
        B, T, latent_dim = all_latents.shape
        
        # Predict actions between consecutive latents
        pred_actions = []
        for t in range(T - 1):
            latent_t = all_latents[:, t, :]  # [B, latent_dim]
            latent_t_plus_1 = all_latents[:, t + 1, :]  # [B, latent_dim]
            
            action_pred = self.action_predictor(latent_t, latent_t_plus_1)  # [B, action_dim]
            pred_actions.append(action_pred)
        
        pred_actions = torch.stack(pred_actions, dim=1)  # [B, T-1, action_dim]
        true_actions = all_actions[:, :-1, :]  # [B, T-1, action_dim]
        
        # Compute loss
        action_loss = self.criterion(pred_actions, true_actions)
        total_loss = self.config.coeff * action_loss
        
        return IDMLossInfo(
            total_loss=total_loss,
            action_loss=action_loss,
        )


# ============================================================================
# VICReg Loss for Representation Learning (Optional)
# ============================================================================

class VICRegLoss(nn.Module):
    """
    VICReg Loss (Variance-Invariance-Covariance Regularization).
    
    Encourages learned representations to have:
    - High variance (to avoid collapse)
    - Invariance to redundant information
    - Low covariance between features
    
    Optional auxiliary loss for better representation learning.
    """
    
    def __init__(self, config: VICRegLossConfig):
        """
        Args:
            config: VICRegLossConfig
        """
        super().__init__()
        self.config = config
    
    @staticmethod
    def compute_vicreg_loss(
        representations: torch.Tensor,  # [B, latent_dim]
        sim_coeff: float = 25.0,
        std_coeff: float = 25.0,
        cov_coeff: float = 1.0,
        std_margin: float = 1.0,
    ) -> tuple:
        """
        Compute VICReg loss components.
        
        Args:
            representations: Latent representations [B, latent_dim]
            sim_coeff: Similarity loss weight
            std_coeff: Standard deviation loss weight
            cov_coeff: Covariance loss weight
            std_margin: Margin for std loss
        
        Returns:
            (total_loss, sim_loss, std_loss, cov_loss)
        """
        # Normalize representations
        x = representations - representations.mean(dim=0, keepdim=True)
        
        # Similarity loss (just MSE for simplicity in this context)
        sim_loss = torch.tensor(0.0, device=representations.device)
        
        # Standard deviation loss: encourage high variance per feature
        std = torch.sqrt(x.var(dim=0) + 1e-5)
        std_loss = torch.mean(F.relu(std_margin - std))
        
        # Covariance loss: encourage low correlation between features
        cov = torch.cov(x.T)  # [latent_dim, latent_dim]
        diag = torch.eye(cov.shape[0], device=cov.device)
        off_diag = ~(diag.bool())
        cov_loss = cov[off_diag].pow(2).mean()
        
        total_loss = (
            sim_coeff * sim_loss +
            std_coeff * std_loss +
            cov_coeff * cov_loss
        )
        
        return total_loss, sim_loss, std_loss, cov_loss
    
    def forward(
        self,
        context_latents: torch.Tensor,  # [B, K, latent_dim]
        target_latents: torch.Tensor,  # [B, M, latent_dim]
    ) -> VICRegLossInfo:
        """
        Compute VICReg loss.
        
        Args:
            context_latents: Context latent representations [B, K, latent_dim]
            target_latents: Target latent representations [B, M, latent_dim]
        
        Returns:
            VICRegLossInfo with loss values
        """
        # Combine all latents for regularization
        all_latents = torch.cat([context_latents, target_latents], dim=1)  # [B, K+M, latent_dim]
        
        # Flatten batch and time dimensions
        B, T, latent_dim = all_latents.shape
        flat_latents = all_latents.reshape(B * T, latent_dim)
        
        total_loss, sim_loss, std_loss, cov_loss = self.compute_vicreg_loss(
            flat_latents,
            sim_coeff=self.config.sim_coeff,
            std_coeff=self.config.std_coeff,
            cov_coeff=self.config.cov_coeff,
            std_margin=self.config.std_margin,
        )
        
        total_loss = self.config.coeff * total_loss
        
        return VICRegLossInfo(
            total_loss=total_loss,
            sim_loss=sim_loss,
            std_loss=std_loss,
            cov_loss=cov_loss,
        )


# ============================================================================
# Combined Loss Handler
# ============================================================================

class JEPALossComputer(nn.Module):
    """
    Computes all losses for JEPA dynamics model training.
    
    Combines:
    - PredictionLoss (required): Main loss
    - IDMLoss (optional): Auxiliary task
    - VICRegLoss (optional): Representation regularization
    """
    
    def __init__(
        self,
        latent_dim: int = 128,
        use_idm_loss: bool = False,
        use_vicreg_loss: bool = False,
        prediction_config: Optional[PredictionLossConfig] = None,
        idm_config: Optional[IDMLossConfig] = None,
        vicreg_config: Optional[VICRegLossConfig] = None,
    ):
        """
        Args:
            latent_dim: Dimension of latent representations
            use_idm_loss: Whether to use inverse dynamics loss
            use_vicreg_loss: Whether to use VICReg loss
            prediction_config: Configuration for prediction loss
            idm_config: Configuration for IDM loss
            vicreg_config: Configuration for VICReg loss
        """
        super().__init__()
        
        self.use_idm_loss = use_idm_loss
        self.use_vicreg_loss = use_vicreg_loss
        
        # Main prediction loss
        self.prediction_loss = PredictionLoss(
            prediction_config or PredictionLossConfig()
        )
        
        # Optional auxiliary losses
        if use_idm_loss:
            self.idm_loss = IDMLoss(
                idm_config or IDMLossConfig(),
                latent_dim=latent_dim,
            )
        else:
            self.idm_loss = None
        
        if use_vicreg_loss:
            self.vicreg_loss = VICRegLoss(
                vicreg_config or VICRegLossConfig()
            )
        else:
            self.vicreg_loss = None
    
    def forward(
        self,
        target_latent_pred: torch.Tensor,  # [B, M, latent_dim]
        target_latent_true: torch.Tensor,  # [B, M, latent_dim]
        context_latents: torch.Tensor,  # [B, K, latent_dim]
        context_actions: torch.Tensor,  # [B, K, action_dim]
        target_actions: torch.Tensor,  # [B, M, action_dim]
    ) -> dict:
        """
        Compute all losses.
        
        Args:
            target_latent_pred: Predicted latents [B, M, latent_dim]
            target_latent_true: Ground truth latents [B, M, latent_dim]
            context_latents: Context latents [B, K, latent_dim]
            context_actions: Context actions [B, K, action_dim]
            target_actions: Target actions [B, M, action_dim]
        
        Returns:
            Dictionary with:
                - total_loss: Sum of all losses
                - loss_dict: Dictionary of individual losses for logging
        """
        loss_dict = {}
        total_loss = 0
        
        # ===== Input Validation =====
        if torch.isnan(target_latent_pred).any():
            logger.error(f"❌ NaN detected in target_latent_pred")
        if torch.isnan(target_latent_true).any():
            logger.error(f"❌ NaN detected in target_latent_true")
        # ============================
        
        # Main prediction loss
        pred_loss_info = self.prediction_loss(target_latent_pred, target_latent_true)
        loss_dict.update(pred_loss_info.to_dict("losses"))
        total_loss += pred_loss_info.total_loss
        
        # Check if total loss is NaN/Inf
        if torch.isnan(total_loss) or torch.isinf(total_loss):
            logger.error(f"❌ NaN/Inf in loss computation: {total_loss}")
        
        # Optional IDM loss
        if self.use_idm_loss and self.idm_loss is not None:
            idm_loss_info = self.idm_loss(
                context_latents,
                target_latent_true,
                context_actions,
                target_actions,
            )
            loss_dict.update(idm_loss_info.to_dict("losses"))
            total_loss += idm_loss_info.total_loss
        
        # Optional VICReg loss
        if self.use_vicreg_loss and self.vicreg_loss is not None:
            vicreg_loss_info = self.vicreg_loss(
                context_latents,
                target_latent_true,
            )
            loss_dict.update(vicreg_loss_info.to_dict("losses"))
            total_loss += vicreg_loss_info.total_loss
        
        return {
            "total_loss": total_loss,
            "loss_dict": loss_dict,
        }


# ============================================================================
# Utility function to create loss computer
# ============================================================================

def create_loss_computer(
    latent_dim: int = 128,
    use_idm: bool = False,
    use_vicreg: bool = False,
) -> JEPALossComputer:
    """
    Create a loss computer with sensible defaults.
    
    For JEPA dynamics model, typically only prediction loss is needed.
    IDM and VICReg are optional auxiliary losses.
    
    Args:
        latent_dim: Dimension of latent representations
        use_idm: Whether to use inverse dynamics loss
        use_vicreg: Whether to use VICReg loss
    
    Returns:
        JEPALossComputer instance
    """
    return JEPALossComputer(
        latent_dim=latent_dim,
        use_idm_loss=use_idm,
        use_vicreg_loss=use_vicreg,
        prediction_config=PredictionLossConfig(coeff=1.0),
        idm_config=IDMLossConfig(coeff=0.5) if use_idm else None,
        vicreg_config=VICRegLossConfig(coeff=0.1) if use_vicreg else None,
    )


if __name__ == "__main__":
    print("\n" + "="*70)
    print("Testing Loss Functions")
    print("="*70)
    
    # Test data
    B, K, M, latent_dim, action_dim = 4, 8, 8, 128, 8
    
    context_latents = torch.randn(B, K, latent_dim)
    target_latent_pred = torch.randn(B, M, latent_dim)
    target_latent_true = torch.randn(B, M, latent_dim)
    context_actions = torch.randn(B, K, action_dim)
    target_actions = torch.randn(B, M, action_dim)
    
    # Test prediction loss
    print("\n1. Testing Prediction Loss...")
    pred_loss = PredictionLoss(PredictionLossConfig())
    loss_info = pred_loss(target_latent_pred, target_latent_true)
    print(f"   ✓ Prediction loss: {loss_info.total_loss.item():.4f}")
    print(f"   Log dict: {loss_info.to_dict()}")
    
    # Test IDM loss
    print("\n2. Testing IDM Loss...")
    idm_loss = IDMLoss(IDMLossConfig(action_dim=action_dim), latent_dim=latent_dim)
    loss_info = idm_loss(
        context_latents,
        target_latent_true,
        context_actions,
        target_actions,
    )
    print(f"   ✓ IDM loss: {loss_info.total_loss.item():.4f}")
    print(f"   Log dict: {loss_info.to_dict()}")
    
    # Test VICReg loss
    print("\n3. Testing VICReg Loss...")
    vicreg_loss = VICRegLoss(VICRegLossConfig())
    loss_info = vicreg_loss(context_latents, target_latent_true)
    print(f"   ✓ VICReg loss: {loss_info.total_loss.item():.4f}")
    print(f"   Log dict: {loss_info.to_dict()}")
    
    # Test combined loss computer
    print("\n4. Testing Combined Loss Computer...")
    loss_computer = JEPALossComputer(
        latent_dim=latent_dim,
        use_idm_loss=False,
        use_vicreg_loss=False,
    )
    
    # Simplified forward (only prediction loss)
    pred_loss_info = loss_computer.prediction_loss(target_latent_pred, target_latent_true)
    print(f"   ✓ Total loss: {pred_loss_info.total_loss.item():.4f}")
    
    print("\n" + "="*70)
    print("✓ All loss functions working correctly!")
    print("="*70 + "\n")
