"""
Evaluation script to visualize trajectories generated from trained JEPA model checkpoints.

Generates predicted future trajectories and compares them with ground truth.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from pathlib import Path
from typing import Dict, Tuple, Optional
import logging

from models import JEPAModel, JEPAConfig
from data import AntMazeJEPADataModule, JEPATrajectoryBatch

logger = logging.getLogger(__name__)


class JEPAEvaluator:
    """Evaluate trained JEPA model on trajectories."""
    
    def __init__(
        self,
        model: JEPAModel,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        """
        Args:
            model: Trained JEPAModel
            device: Device to run evaluation on
        """
        self.model = model.to(device).eval()
        self.device = torch.device(device)
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        logger.info(f"Loaded model from {checkpoint_path}")
    
    @torch.no_grad()
    def predict_trajectory(
        self,
        context_states: torch.Tensor,  # [K, state_dim]
        context_actions: torch.Tensor,  # [K, action_dim]
        target_actions: torch.Tensor,  # [M, action_dim]
    ) -> torch.Tensor:
        """
        Generate predicted trajectory from context and target actions.
        
        Args:
            context_states: Past states [K, state_dim]
            context_actions: Actions in context [K, action_dim]
            target_actions: Future actions to apply [M, action_dim]
        
        Returns:
            Predicted latent representations [M, latent_dim]
        """
        # Add batch dimension
        context_states = context_states.unsqueeze(0).to(self.device)
        context_actions = context_actions.unsqueeze(0).to(self.device)
        target_actions = target_actions.unsqueeze(0).to(self.device)
        
        # Forward pass
        output = self.model.forward_prior(
            context_states,
            context_actions,
            target_actions,
        )
        
        # Remove batch dimension
        pred_latent = output.target_latent_pred.squeeze(0)  # [M, latent_dim]
        
        return pred_latent
    
    @torch.no_grad()
    def evaluate_batch(
        self,
        batch: JEPATrajectoryBatch,
    ) -> Dict[str, float]:
        """
        Evaluate on a batch.
        
        Args:
            batch: JEPATrajectoryBatch
        
        Returns:
            Dictionary with metrics
        """
        batch_gpu = JEPATrajectoryBatch(
            context_states=batch.context_states.to(self.device),
            context_actions=batch.context_actions.to(self.device),
            target_states=batch.target_states.to(self.device),
            target_actions=batch.target_actions.to(self.device),
            episode_indices=batch.episode_indices.to(self.device) if batch.episode_indices is not None else None,
        )
        
        # Forward pass
        output = self.model(
            batch_gpu.context_states,
            batch_gpu.context_actions,
            batch_gpu.target_states,
            batch_gpu.target_actions,
        )
        
        # Compute L2 distance between predicted and true latents
        pred_latent = output.target_latent_pred  # [B, M, latent_dim]
        true_latent = output.target_latent_true  # [B, M, latent_dim]
        
        # MSE loss
        mse_loss = ((pred_latent - true_latent) ** 2).mean()
        
        # Per-timestep MSE
        mse_per_step = ((pred_latent - true_latent) ** 2).mean(dim=(0, 2))  # [M]
        
        # Cosine similarity
        pred_norm = pred_latent / (torch.norm(pred_latent, dim=-1, keepdim=True) + 1e-8)
        true_norm = true_latent / (torch.norm(true_latent, dim=-1, keepdim=True) + 1e-8)
        cosine_sim = (pred_norm * true_norm).sum(dim=-1).mean()
        
        metrics = {
            "mse_loss": mse_loss.item(),
            "cosine_similarity": cosine_sim.item(),
        }
        
        # Add per-step MSE
        for i, mse_step in enumerate(mse_per_step):
            metrics[f"mse_step_{i}"] = mse_step.item()
        
        return metrics


class TrajectoryVisualizer:
    """Visualize predicted vs ground truth trajectories."""
    
    def __init__(self, output_dir: str = "./trajectory_visualizations"):
        """
        Args:
            output_dir: Directory to save visualizations
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def plot_state_trajectory(
        self,
        true_states: np.ndarray,  # [T, state_dim]
        pred_latents: np.ndarray,  # [T, latent_dim]
        true_latents: np.ndarray,  # [T, latent_dim]
        actions: np.ndarray,  # [T, action_dim]
        context_length: int,
        episode_id: int = 0,
        step_id: int = 0,
    ):
        """
        Plot trajectory comparison.
        
        Args:
            true_states: Ground truth states
            pred_latents: Predicted latent representations
            true_latents: Ground truth latent representations
            actions: Applied actions
            context_length: Length of context window
            episode_id: Episode identifier
            step_id: Step identifier
        """
        T, state_dim = true_states.shape
        latent_dim = pred_latents.shape[1]
        action_dim = actions.shape[1]
        
        # Create figure with subplots
        fig, axes = plt.subplots(3, 2, figsize=(14, 12))
        fig.suptitle(
            f"Trajectory Analysis - Episode {episode_id}, Step {step_id}",
            fontsize=16,
            fontweight="bold",
        )
        
        # Plot 1: State trajectory (first 3 dimensions)
        ax = axes[0, 0]
        for dim in range(min(3, state_dim)):
            ax.plot(true_states[:, dim], marker="o", label=f"State dim {dim}")
        ax.axvline(x=context_length - 1, color="red", linestyle="--", label="Context/Target boundary")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("State value")
        ax.set_title("State Trajectory (first 3 dims)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Actions
        ax = axes[0, 1]
        for dim in range(min(3, action_dim)):
            ax.plot(actions[:, dim], marker="s", label=f"Action dim {dim}")
        ax.axvline(x=context_length - 1, color="red", linestyle="--")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Action value")
        ax.set_title("Applied Actions (first 3 dims)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 3: Predicted vs True latents (first 3 dimensions)
        ax = axes[1, 0]
        for dim in range(min(3, latent_dim)):
            ax.plot(true_latents[:, dim], marker="o", label=f"True lat {dim}", linewidth=2)
            ax.plot(pred_latents[:, dim], marker="x", linestyle="--", label=f"Pred lat {dim}")
        ax.axvline(x=context_length - 1, color="red", linestyle="--")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Latent value")
        ax.set_title("Latent Representations (first 3 dims)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 4: Prediction error over time
        ax = axes[1, 1]
        pred_error = np.linalg.norm(pred_latents - true_latents, axis=1)
        ax.plot(pred_error, marker="o", color="red", linewidth=2)
        ax.axvline(x=context_length - 1, color="red", linestyle="--")
        ax.fill_between(range(context_length), 0, pred_error[:context_length], alpha=0.3, label="Context")
        ax.fill_between(range(context_length, T), 0, pred_error[context_length:], alpha=0.3, color="orange", label="Target")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("L2 Prediction Error")
        ax.set_title("Prediction Error Over Time")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 5: Latent space magnitude
        ax = axes[2, 0]
        true_mag = np.linalg.norm(true_latents, axis=1)
        pred_mag = np.linalg.norm(pred_latents, axis=1)
        ax.plot(true_mag, marker="o", label="True", linewidth=2)
        ax.plot(pred_mag, marker="x", linestyle="--", label="Predicted")
        ax.axvline(x=context_length - 1, color="red", linestyle="--")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Latent magnitude")
        ax.set_title("Latent Representation Magnitude")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 6: Cosine similarity
        ax = axes[2, 1]
        cosine_sims = []
        for t in range(T):
            pred_norm = pred_latents[t] / (np.linalg.norm(pred_latents[t]) + 1e-8)
            true_norm = true_latents[t] / (np.linalg.norm(true_latents[t]) + 1e-8)
            sim = np.dot(pred_norm, true_norm)
            cosine_sims.append(sim)
        
        cosine_sims = np.array(cosine_sims)
        ax.plot(cosine_sims, marker="o", color="green", linewidth=2)
        ax.axvline(x=context_length - 1, color="red", linestyle="--")
        ax.axhline(y=1.0, color="gray", linestyle=":", alpha=0.5, label="Perfect match")
        ax.set_ylim([-1.1, 1.1])
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Cosine similarity")
        ax.set_title("Cosine Similarity (Context vs Target)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save figure
        save_path = self.output_dir / f"trajectory_episode{episode_id}_step{step_id}.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved trajectory visualization to {save_path}")
        plt.close()
    
    def plot_latent_space_evolution(
        self,
        context_latents: np.ndarray,  # [K, latent_dim]
        pred_latents: np.ndarray,  # [M, latent_dim]
        true_latents: np.ndarray,  # [M, latent_dim]
        episode_id: int = 0,
        step_id: int = 0,
    ):
        """
        Plot evolution in 2D latent space (using first 2 PCA components).
        
        Args:
            context_latents: Context latent representations
            pred_latents: Predicted latents
            true_latents: True latents
            episode_id: Episode identifier
            step_id: Step identifier
        """
        try:
            from sklearn.decomposition import PCA
        except ImportError:
            logger.warning("scikit-learn not available, skipping PCA visualization")
            return
        
        # Combine all latents for PCA
        all_latents = np.concatenate([context_latents, pred_latents, true_latents], axis=0)
        
        # Apply PCA to 2D
        pca = PCA(n_components=2)
        all_latents_2d = pca.fit_transform(all_latents)
        
        K = context_latents.shape[0]
        M = pred_latents.shape[0]
        
        context_2d = all_latents_2d[:K]
        pred_2d = all_latents_2d[K:K+M]
        true_2d = all_latents_2d[K+M:]
        
        # Plot
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Context trajectory
        ax.plot(context_2d[:, 0], context_2d[:, 1], "b-", linewidth=2, label="Context")
        ax.scatter(context_2d[:, 0], context_2d[:, 1], c="blue", s=50, alpha=0.7)
        ax.scatter(context_2d[-1, 0], context_2d[-1, 1], c="blue", s=200, marker="*", zorder=5, label="Context end")
        
        # True trajectory
        ax.plot(true_2d[:, 0], true_2d[:, 1], "g-", linewidth=2, label="True future")
        ax.scatter(true_2d[:, 0], true_2d[:, 1], c="green", s=50, alpha=0.7)
        ax.scatter(true_2d[-1, 0], true_2d[-1, 1], c="green", s=200, marker="*", zorder=5, label="True end")
        
        # Predicted trajectory
        ax.plot(pred_2d[:, 0], pred_2d[:, 1], "r--", linewidth=2, label="Predicted future")
        ax.scatter(pred_2d[:, 0], pred_2d[:, 1], c="red", s=50, alpha=0.7, marker="x")
        ax.scatter(pred_2d[-1, 0], pred_2d[-1, 1], c="red", s=200, marker="X", zorder=5, label="Pred end")
        
        # Connect start points
        ax.annotate("", xy=(true_2d[0, 0], true_2d[0, 1]), xytext=(context_2d[-1, 0], context_2d[-1, 1]),
                   arrowprops=dict(arrowstyle="->", color="green", lw=1.5, alpha=0.5))
        ax.annotate("", xy=(pred_2d[0, 0], pred_2d[0, 1]), xytext=(context_2d[-1, 0], context_2d[-1, 1]),
                   arrowprops=dict(arrowstyle="->", color="red", lw=1.5, alpha=0.5, linestyle="--"))
        
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
        ax.set_title(f"Latent Space Evolution - Episode {episode_id}, Step {step_id}")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save
        save_path = self.output_dir / f"latent_evolution_episode{episode_id}_step{step_id}.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved latent evolution visualization to {save_path}")
        plt.close()


def evaluate_checkpoint(
    checkpoint_path: str,
    data_module: AntMazeJEPADataModule,
    num_samples: int = 5,
    visualize: bool = True,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    """
    Evaluate a checkpoint and visualize trajectories.
    
    Args:
        checkpoint_path: Path to checkpoint file
        data_module: Data module with dataloaders
        num_samples: Number of samples to visualize
        visualize: Whether to create visualizations
        device: Device to run on
    """
    logger.info(f"Evaluating checkpoint: {checkpoint_path}")
    
    # Load model
    from trainer import TrainerConfig
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config_dict = checkpoint["config"]
    config = TrainerConfig(**config_dict)
    
    from models import build_jepa_model
    model = build_jepa_model(
        state_dim=config.state_dim,
        action_dim=config.action_dim,
        latent_dim=config.latent_dim,
        context_length=config.context_length,
        target_length=config.target_length,
    )
    
    # Initialize evaluator
    evaluator = JEPAEvaluator(model, device=device)
    evaluator.load_checkpoint(checkpoint_path)
    
    # Initialize visualizer
    visualizer = TrajectoryVisualizer() if visualize else None
    
    # Evaluate on validation set
    val_loader = data_module.get_val_dataloader()
    
    metrics_list = []
    
    logger.info(f"Evaluating on {num_samples} samples...")
    for sample_idx, batch in enumerate(val_loader):
        if sample_idx >= num_samples:
            break
        
        # Evaluate batch
        metrics = evaluator.evaluate_batch(batch)
        metrics_list.append(metrics)
        
        logger.info(f"Sample {sample_idx}: MSE={metrics['mse_loss']:.4f}, Cosine similarity={metrics['cosine_similarity']:.4f}")
        
        # Visualize if requested
        if visualize:
            # Move to CPU for visualization
            context_states = batch.context_states[0].cpu().numpy()  # [K, state_dim]
            context_actions = batch.context_actions[0].cpu().numpy()  # [K, action_dim]
            target_states = batch.target_states[0].cpu().numpy()  # [M, state_dim]
            target_actions = batch.target_actions[0].cpu().numpy()  # [M, action_dim]
            
            # Get predictions
            pred_output = evaluator.model.forward_prior(
                batch.context_states[[0]].to(device),
                batch.context_actions[[0]].to(device),
                batch.target_actions[[0]].to(device),
            )
            
            pred_latents = pred_output.target_latent_pred[0].cpu().numpy()  # [M, latent_dim]
            
            # Get true latents
            with torch.no_grad():
                true_latents = evaluator.model._encode_with_ema(
                    batch.target_states[[0]].to(device),
                    batch.target_actions[[0]].to(device),
                )[0].cpu().numpy()  # [M, latent_dim]
            
            # Get context latents
            context_enc = evaluator.model.encoder(
                batch.context_states[[0]].to(device),
                batch.context_actions[[0]].to(device),
            )
            context_latents = context_enc.latent[0].cpu().numpy()  # [K, latent_dim]
            
            # Combine for full trajectory
            all_states = np.concatenate([context_states, target_states], axis=0)
            all_actions = np.concatenate([context_actions, target_actions], axis=0)
            all_pred_latents = np.concatenate([context_latents, pred_latents], axis=0)
            all_true_latents = np.concatenate([context_latents, true_latents], axis=0)
            
            episode_id = batch.episode_indices[0].item() if batch.episode_indices is not None else 0
            
            # Plot state trajectory
            visualizer.plot_state_trajectory(
                true_states=all_states,
                pred_latents=all_pred_latents,
                true_latents=all_true_latents,
                actions=all_actions,
                context_length=config.context_length,
                episode_id=episode_id,
                step_id=sample_idx,
            )
            
            # Plot latent evolution
            visualizer.plot_latent_space_evolution(
                context_latents=context_latents,
                pred_latents=pred_latents,
                true_latents=true_latents,
                episode_id=episode_id,
                step_id=sample_idx,
            )
    
    # Print summary statistics
    print("\n" + "="*70)
    print("Evaluation Summary")
    print("="*70)
    
    avg_mse = np.mean([m["mse_loss"] for m in metrics_list])
    avg_cosine = np.mean([m["cosine_similarity"] for m in metrics_list])
    
    print(f"Average MSE Loss: {avg_mse:.6f}")
    print(f"Average Cosine Similarity: {avg_cosine:.4f}")
    
    # Per-step analysis
    num_steps = config.target_length
    print(f"\nPer-step analysis (target_length={num_steps}):")
    for step in range(num_steps):
        step_mses = [m.get(f"mse_step_{step}", 0) for m in metrics_list]
        avg_step_mse = np.mean(step_mses)
        print(f"  Step {step:2d}: MSE = {avg_step_mse:.6f}")
    
    print("="*70)
    
    if visualize:
        print(f"\nVisualizations saved to: {visualizer.output_dir}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    
    # Example usage
    from trainer import TrainerConfig
    
    config = TrainerConfig()
    data_module = AntMazeJEPADataModule(
        env_name=config.env_name,
        cache_dir=config.data_dir,
        context_length=config.context_length,
        target_length=config.target_length,
    )
    data_module.setup()
    
    # Evaluate a checkpoint (replace with actual checkpoint path)
    checkpoint_path = "./checkpoints/checkpoint_epoch000.pt"
    
    try:
        evaluate_checkpoint(
            checkpoint_path=checkpoint_path,
            data_module=data_module,
            num_samples=5,
            visualize=True,
        )
    except FileNotFoundError:
        print(f"Checkpoint not found at {checkpoint_path}")
        print("Train a model first using trainer.py")
