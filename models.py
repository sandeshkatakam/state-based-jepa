"""
JEPA-based Planning and Dynamics Models for Ant-Maze Navigation.

This module provides the core models for training JEPA on offline RL trajectories
from the ant-maze environment using the custom data loader.

Models:
    - StateActionEncoder: MLP-based encoder for state+action pairs
    - JEPADynamicsPredictor: GRU-based predictor for latent state evolution
    - JEPAModel: Complete JEPA architecture combining encoder and predictor
    - HierarchicalJEPA: Two-level hierarchical JEPA 
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, NamedTuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from abc import ABC, abstractmethod
import logging

logger = logging.getLogger(__name__)


# ============================================================================
# Configuration Classes
# ============================================================================

@dataclass
class EncoderConfig:
    """Configuration for state+action encoder."""
    
    state_dim: int = 29  # Ant-maze state dimension
    action_dim: int = 8  # Ant-maze action dimension
    latent_dim: int = 128
    hidden_dims: Tuple[int, ...] = field(default_factory=lambda: (256, 256))
    activation: str = "relu"
    use_layer_norm: bool = True
    dropout: float = 0.0
    output_activation: Optional[str] = None


@dataclass
class PredictorConfig:
    """Configuration for dynamics predictor."""
    
    latent_dim: int = 128
    action_dim: int = 8
    hidden_dim: int = 256
    num_layers: int = 2
    dropout: float = 0.1
    rnn_type: str = "gru"  # "gru" or "lstm"
    use_layer_norm: bool = True
    bidirectional: bool = False


@dataclass
class JEPAConfig:
    """Complete JEPA model configuration."""
    
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    
    # EMA (Exponential Moving Average) for encoder
    use_ema: bool = True
    ema_momentum: float = 0.999
    
    # Training specifics
    context_length: int = 8
    target_length: int = 8
    
    # Representation learning
    use_vicreg_loss: bool = False
    use_idm_loss: bool = False  # Inverse dynamics model


# ============================================================================
# Output Data Structures
# ============================================================================

class EncoderOutput(NamedTuple):
    """Output from state+action encoder."""
    
    latent: torch.Tensor  # [*, latent_dim]
    reconstructed: Optional[torch.Tensor] = None  # [*, state_dim + action_dim]


class PredictorOutput(NamedTuple):
    """Output from dynamics predictor."""
    
    predictions: torch.Tensor  # [B, M, latent_dim] - predicted latents
    hidden_states: Optional[torch.Tensor] = None  # [B, num_layers, hidden_dim]


class JEPAForwardResult(NamedTuple):
    """Complete output from JEPA forward pass."""
    
    # Predicted latent representations
    target_latent_pred: torch.Tensor  # [B, M, latent_dim]
    
    # Ground truth latent representations (from EMA encoder)
    target_latent_true: torch.Tensor  # [B, M, latent_dim]
    
    # Context encodings
    context_latent: torch.Tensor  # [B, K, latent_dim]
    
    # Additional outputs for losses
    encoder_output: Optional[EncoderOutput] = None
    predictor_output: Optional[PredictorOutput] = None


# ============================================================================
# Building Blocks
# ============================================================================

class LayerNormActivation(nn.Module):
    """Layer normalization followed by activation."""
    
    def __init__(self, dim: int, activation: str = "relu", use_norm: bool = True):
        super().__init__()
        self.use_norm = use_norm
        if use_norm:
            self.norm = nn.LayerNorm(dim)
        self.activation = self._get_activation(activation)
    
    @staticmethod
    def _get_activation(name: str) -> nn.Module:
        """Get activation function."""
        if name == "relu":
            return nn.ReLU(inplace=True)
        elif name == "gelu":
            return nn.GELU()
        elif name == "elu":
            return nn.ELU()
        elif name == "mish":
            return nn.Mish()
        else:
            raise ValueError(f"Unknown activation: {name}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_norm:
            x = self.norm(x)
        return self.activation(x)


# ============================================================================
# Encoder: State + Action → Latent
# ============================================================================

class StateActionEncoder(nn.Module):
    """
    MLP-based encoder that processes concatenated state and action vectors.
    
    Produces latent representations suitable for JEPA training.
    Can be applied to individual timesteps or sequences.
    """
    
    def __init__(self, config: EncoderConfig):
        """
        Args:
            config: EncoderConfig with model hyperparameters
        """
        super().__init__()
        self.config = config
        
        input_dim = config.state_dim + config.action_dim
        
        # Build MLP layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in config.hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if config.use_layer_norm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(self._get_activation(config.activation))
            if config.dropout > 0:
                layers.append(nn.Dropout(config.dropout))
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, config.latent_dim))
        if config.output_activation:
            layers.append(self._get_activation(config.output_activation))
        
        self.net = nn.Sequential(*layers)
    
    @staticmethod
    def _get_activation(name: str) -> nn.Module:
        """Get activation function."""
        if name == "relu":
            return nn.ReLU(inplace=True)
        elif name == "gelu":
            return nn.GELU()
        elif name == "elu":
            return nn.ELU()
        elif name == "mish":
            return nn.Mish()
        else:
            raise ValueError(f"Unknown activation: {name}")
    
    def forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
    ) -> EncoderOutput:
        """
        Encode state+action pairs to latent space.
        
        Args:
            states: State vectors [..., state_dim]
            actions: Action vectors [..., action_dim]
        
        Returns:
            EncoderOutput with latent representation
        """
        # Preserve input shape
        original_shape = states.shape[:-1]
        
        # Flatten if needed
        states_flat = states.reshape(-1, self.config.state_dim)
        actions_flat = actions.reshape(-1, self.config.action_dim)
        
        # Concatenate
        x = torch.cat([states_flat, actions_flat], dim=-1)
        
        # Encode
        latent_flat = self.net(x)
        
        # Reshape back to original batch shape
        latent = latent_flat.reshape(*original_shape, self.config.latent_dim)
        
        return EncoderOutput(latent=latent)


# ============================================================================
# Predictor: Latent + Actions → Future Latents
# ============================================================================

class JEPADynamicsPredictor(nn.Module):
    """
    RNN-based predictor for JEPA dynamics model.
    
    Predicts future latent representations given:
    - Context latent encoding
    - Context actions
    - Target actions
    """
    
    def __init__(self, config: PredictorConfig):
        """
        Args:
            config: PredictorConfig with model hyperparameters
        """
        super().__init__()
        self.config = config
        
        # RNN that processes latent + action
        self.rnn = self._build_rnn(
            input_size=config.latent_dim + config.action_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
            rnn_type=config.rnn_type,
            bidirectional=config.bidirectional,
        )
        
        # Output projection to latent space
        rnn_output_size = config.hidden_dim * (2 if config.bidirectional else 1)
        self.output_proj = nn.Linear(rnn_output_size, config.latent_dim)
        
        if config.use_layer_norm:
            self.output_norm = nn.LayerNorm(config.latent_dim)
        else:
            self.output_norm = None
    
    @staticmethod
    def _build_rnn(
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
        rnn_type: str,
        bidirectional: bool,
    ) -> nn.Module:
        """Build RNN module."""
        if rnn_type == "gru":
            return nn.GRU(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout,
                bidirectional=bidirectional,
            )
        elif rnn_type == "lstm":
            return nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout,
                bidirectional=bidirectional,
            )
        else:
            raise ValueError(f"Unknown RNN type: {rnn_type}")
    
    def forward(
        self,
        context_latent: torch.Tensor,  # [B, K, latent_dim]
        context_actions: torch.Tensor,  # [B, K, action_dim]
        target_actions: torch.Tensor,  # [B, M, action_dim]
    ) -> PredictorOutput:
        """
        Predict future latent representations.
        
        Args:
            context_latent: Latent encoding of context window [B, K, latent_dim]
            context_actions: Actions in context window [B, K, action_dim]
            target_actions: Actions in target window [B, M, action_dim]
        
        Returns:
            PredictorOutput with predicted latents [B, M, latent_dim]
        """
        B, K, _ = context_latent.shape
        M = target_actions.shape[1]
        
        # Concatenate latent + action for RNN input
        # [B, K, latent_dim + action_dim]
        rnn_input = torch.cat([context_latent, context_actions], dim=-1)
        
        # Process context through RNN to get final hidden state
        rnn_out, hidden = self.rnn(rnn_input)  # rnn_out: [B, K, hidden_dim]
        
        # Use final RNN output as starting point for predictions
        current_state = rnn_out[:, -1:, :]  # [B, 1, hidden_dim]
        
        # Generate predictions for target window
        predictions = []
        current_hidden = hidden
        
        for t in range(M):
            # Get target action for this step
            action_t = target_actions[:, t:t+1, :]  # [B, 1, action_dim]
            
            # Use previous output or initialize
            if t == 0:
                # Use context latent as first prediction (from context)
                pred_latent_t = context_latent[:, -1:, :]  # [B, 1, latent_dim]
            else:
                # Use previous prediction
                pred_latent_t = predictions[-1]  # [B, 1, latent_dim]
            
            # Create RNN input: concatenate predicted latent with action
            rnn_input_t = torch.cat([pred_latent_t, action_t], dim=-1)  # [B, 1, latent_dim + action_dim]
            
            # Step through RNN
            out_t, current_hidden = self.rnn(rnn_input_t, current_hidden)  # out_t: [B, 1, hidden_dim]
            
            # Project to latent space
            latent_pred_t = self.output_proj(out_t)  # [B, 1, latent_dim]
            if self.output_norm:
                latent_pred_t = self.output_norm(latent_pred_t)
            
            predictions.append(latent_pred_t)
        
        # Stack all predictions
        target_latent_pred = torch.cat(predictions, dim=1)  # [B, M, latent_dim]
        
        return PredictorOutput(
            predictions=target_latent_pred,
            hidden_states=current_hidden,
        )


# ============================================================================
# Main JEPA Model
# ============================================================================

class JEPAModel(nn.Module):
    """
    Complete JEPA Architecture for Ant-Maze Navigation.
    
    Combines:
    1. Encoder: Encodes state+action pairs to latent space
    2. EMA Encoder: Momentum-updated copy of encoder (target network)
    3. Predictor: Predicts future latent representations
    
    Training objective: Minimize difference between predicted and true future latents.
    """
    
    def __init__(self, config: JEPAConfig):
        """
        Args:
            config: JEPAConfig with all model hyperparameters
        """
        super().__init__()
        self.config = config
        
        # Main encoder
        self.encoder = StateActionEncoder(config.encoder)
        
        # EMA encoder (target network)
        if config.use_ema:
            self.ema_encoder = StateActionEncoder(config.encoder)
            self.ema_encoder.load_state_dict(self.encoder.state_dict())
            for param in self.ema_encoder.parameters():
                param.requires_grad = False
        else:
            self.ema_encoder = None
        
        # Predictor
        self.predictor = JEPADynamicsPredictor(config.predictor)
        
        # Ensure latent dimensions match
        assert config.encoder.latent_dim == config.predictor.latent_dim, \
            "Encoder and predictor latent dimensions must match"
    
    def update_ema(self):
        """Update EMA encoder weights (momentum update)."""
        if not self.config.use_ema or self.ema_encoder is None:
            return
        
        with torch.no_grad():
            for param, ema_param in zip(
                self.encoder.parameters(),
                self.ema_encoder.parameters()
            ):
                ema_param.data.mul_(self.config.ema_momentum).add_(
                    param.data,
                    alpha=1 - self.config.ema_momentum
                )
    
    @torch.no_grad()
    def _encode_with_ema(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
    ) -> torch.Tensor:
        """Encode using EMA encoder (no gradient)."""
        if self.ema_encoder is None:
            # Fallback to main encoder if EMA disabled
            return self.encoder(states, actions).latent
        
        return self.ema_encoder(states, actions).latent
    
    def forward(
        self,
        context_states: torch.Tensor,  # [B, K, state_dim]
        context_actions: torch.Tensor,  # [B, K, action_dim]
        target_states: torch.Tensor,  # [B, M, state_dim]
        target_actions: torch.Tensor,  # [B, M, action_dim]
    ) -> JEPAForwardResult:
        """
        Forward pass for JEPA training.
        
        Args:
            context_states: Past states [B, K, state_dim]
            context_actions: Actions in context [B, K, action_dim]
            target_states: Future states [B, M, state_dim]
            target_actions: Actions in target [B, M, action_dim]
        
        Returns:
            JEPAForwardResult with predictions and targets
        """
        # Encode context (with gradients for training)
        context_enc = self.encoder(context_states, context_actions)
        context_latent = context_enc.latent  # [B, K, latent_dim]
        
        # Predict target latents
        pred_output = self.predictor(
            context_latent,
            context_actions,
            target_actions,
        )
        target_latent_pred = pred_output.predictions  # [B, M, latent_dim]
        
        # Encode target with EMA encoder (no gradients)
        target_latent_true = self._encode_with_ema(
            target_states,
            target_actions,
        )  # [B, M, latent_dim]
        
        return JEPAForwardResult(
            target_latent_pred=target_latent_pred,
            target_latent_true=target_latent_true,
            context_latent=context_latent,
            encoder_output=context_enc,
            predictor_output=pred_output,
        )
    
    def forward_prior(
        self,
        context_states: torch.Tensor,
        context_actions: torch.Tensor,
        target_actions: torch.Tensor,
    ) -> JEPAForwardResult:
        """
        Forward pass for planning/inference (without true target labels).
        
        Uses EMA encoder for context if available.
        Useful for planning where you only have past states and future actions.
        
        Args:
            context_states: Past states [B, K, state_dim]
            context_actions: Actions in context [B, K, action_dim]
            target_actions: Actions to apply [B, M, action_dim]
        
        Returns:
            JEPAForwardResult with predictions
        """
        # Encode context with EMA encoder for stability
        context_latent = self._encode_with_ema(
            context_states,
            context_actions,
        )  # [B, K, latent_dim]
        
        # Predict future latents given actions
        pred_output = self.predictor(
            context_latent,
            context_actions,
            target_actions,
        )
        target_latent_pred = pred_output.predictions  # [B, M, latent_dim]
        
        return JEPAForwardResult(
            target_latent_pred=target_latent_pred,
            target_latent_true=None,
            context_latent=context_latent,
            encoder_output=None,
            predictor_output=pred_output,
        )
    
    def get_encoder(self) -> StateActionEncoder:
        """Get the main encoder."""
        return self.encoder
    
    def get_predictor(self) -> JEPADynamicsPredictor:
        """Get the predictor."""
        return self.predictor


# ============================================================================
# Hierarchical JEPA (Optional Future Implementation)
# ============================================================================

class HierarchicalJEPAConfig:
    """Configuration for two-level hierarchical JEPA."""
    
    def __init__(
        self,
        level1_config: Optional[JEPAConfig] = None,
        level2_config: Optional[JEPAConfig] = None,
        step_skip: int = 4,  # Level 2 operates at this time scale
        freeze_level1: bool = False,
    ):
        self.level1_config = level1_config or JEPAConfig()
        self.level2_config = level2_config or JEPAConfig()
        self.step_skip = step_skip
        self.freeze_level1 = freeze_level1


class HierarchicalJEPA(nn.Module):
    """
    Two-level hierarchical JEPA for multi-scale prediction.
    
    Level 1: Fine-grained predictions at original timestep
    Level 2: Abstract predictions at longer timescale (step_skip)
    
    This allows the model to learn both local dynamics and high-level planning.
    """
    
    def __init__(self, config: HierarchicalJEPAConfig):
        """
        Args:
            config: HierarchicalJEPAConfig with both level configurations
        """
        super().__init__()
        self.config = config
        
        self.level1 = JEPAModel(config.level1_config)
        self.level2 = JEPAModel(config.level2_config)
        
        if config.freeze_level1:
            for param in self.level1.parameters():
                param.requires_grad = False
    
    def forward_level1(
        self,
        context_states: torch.Tensor,
        context_actions: torch.Tensor,
        target_states: torch.Tensor,
        target_actions: torch.Tensor,
    ) -> JEPAForwardResult:
        """Forward pass for level 1 (fine-grained)."""
        return self.level1(
            context_states,
            context_actions,
            target_states,
            target_actions,
        )
    
    def forward_level2(
        self,
        # Subsampled by step_skip
        context_states_l2: torch.Tensor,
        context_actions_l2: torch.Tensor,
        target_states_l2: torch.Tensor,
        target_actions_l2: torch.Tensor,
    ) -> JEPAForwardResult:
        """Forward pass for level 2 (abstract)."""
        return self.level2(
            context_states_l2,
            context_actions_l2,
            target_states_l2,
            target_actions_l2,
        )
    
    def forward(
        self,
        context_states: torch.Tensor,
        context_actions: torch.Tensor,
        target_states: torch.Tensor,
        target_actions: torch.Tensor,
    ) -> Tuple[JEPAForwardResult, JEPAForwardResult]:
        """
        Forward pass for both levels.
        
        Returns:
            (level1_output, level2_output)
        """
        # Level 1: full resolution
        l1_output = self.forward_level1(
            context_states,
            context_actions,
            target_states,
            target_actions,
        )
        
        # Level 2: subsampled
        skip = self.config.step_skip
        context_states_l2 = context_states[::skip]
        context_actions_l2 = context_actions[::skip]
        target_states_l2 = target_states[::skip]
        target_actions_l2 = target_actions[::skip]
        
        l2_output = self.forward_level2(
            context_states_l2,
            context_actions_l2,
            target_states_l2,
            target_actions_l2,
        )
        
        return l1_output, l2_output
    
    def update_ema(self):
        """Update EMA for both levels."""
        self.level1.update_ema()
        self.level2.update_ema()


# ============================================================================
# Model Factory
# ============================================================================

def build_jepa_model(
    state_dim: int = 29,
    action_dim: int = 8,
    latent_dim: int = 128,
    context_length: int = 8,
    target_length: int = 8,
    use_ema: bool = True,
    ema_momentum: float = 0.999,
    **kwargs
) -> JEPAModel:
    """
    Factory function to build JEPA model with common defaults.
    
    Args:
        state_dim: Dimension of state vectors
        action_dim: Dimension of action vectors
        latent_dim: Latent representation dimension
        context_length: Length of context window
        target_length: Length of target window
        use_ema: Whether to use EMA encoder
        ema_momentum: EMA momentum parameter
        **kwargs: Additional arguments for configs
    
    Returns:
        JEPAModel instance
    """
    encoder_config = EncoderConfig(
        state_dim=state_dim,
        action_dim=action_dim,
        latent_dim=latent_dim,
        **{k: v for k, v in kwargs.items() if k.startswith("encoder_")}
    )
    
    predictor_config = PredictorConfig(
        latent_dim=latent_dim,
        action_dim=action_dim,
        **{k: v for k, v in kwargs.items() if k.startswith("predictor_")}
    )
    
    jepa_config = JEPAConfig(
        encoder=encoder_config,
        predictor=predictor_config,
        use_ema=use_ema,
        ema_momentum=ema_momentum,
        context_length=context_length,
        target_length=target_length,
    )
    
    return JEPAModel(jepa_config)


# ============================================================================
# Integration Utilities
# ============================================================================

def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_summary(model: nn.Module) -> Dict[str, int]:
    """Get summary of model architecture."""
    summary = {}
    
    if isinstance(model, JEPAModel):
        summary["encoder_params"] = count_parameters(model.encoder)
        summary["predictor_params"] = count_parameters(model.predictor)
        if model.ema_encoder:
            summary["ema_encoder_params"] = count_parameters(model.ema_encoder)
        summary["total_params"] = count_parameters(model)
    
    return summary


if __name__ == "__main__":
    # Test instantiation and forward pass
    print("\n" + "="*70)
    print("Testing JEPA Model")
    print("="*70)
    
    # Create config and model
    config = JEPAConfig(
        encoder=EncoderConfig(state_dim=29, action_dim=8, latent_dim=128),
        predictor=PredictorConfig(latent_dim=128, action_dim=8),
        context_length=8,
        target_length=8,
    )
    
    model = JEPAModel(config)
    
    # Print model summary
    summary = get_model_summary(model)
    print("\nModel Summary:")
    for key, val in summary.items():
        print(f"  {key}: {val:,}")
    
    # Test forward pass with dummy data
    B, K, M = 4, 8, 8  # batch, context_length, target_length
    state_dim, action_dim = 29, 8
    
    context_states = torch.randn(B, K, state_dim)
    context_actions = torch.randn(B, K, action_dim)
    target_states = torch.randn(B, M, state_dim)
    target_actions = torch.randn(B, M, action_dim)
    
    print(f"\nTest Input Shapes:")
    print(f"  context_states: {context_states.shape}")
    print(f"  context_actions: {context_actions.shape}")
    print(f"  target_states: {target_states.shape}")
    print(f"  target_actions: {target_actions.shape}")
    
    # Forward pass
    output = model(context_states, context_actions, target_states, target_actions)
    
    print(f"\nTest Output Shapes:")
    print(f"  target_latent_pred: {output.target_latent_pred.shape}")
    print(f"  target_latent_true: {output.target_latent_true.shape}")
    print(f"  context_latent: {output.context_latent.shape}")
    
    # Test EMA update
    model.update_ema()
    print(f"\n✓ EMA updated successfully")
    
    # Test forward_prior (planning)
    output_prior = model.forward_prior(context_states, context_actions, target_actions)
    print(f"✓ Forward prior (planning) successful")
    print(f"  Predicted latent shape: {output_prior.target_latent_pred.shape}")
    
    print("\n" + "="*70)
    print("✓ All tests passed!")
    print("="*70 + "\n")
