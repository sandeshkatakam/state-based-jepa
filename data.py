"""
JEPA-style data loader for ant-maze navigation environment.

Loads offline RL trajectories from OGBench and formats them for JEPA training:
- context_states: past states [sₜ₋ₖ, sₜ₋ₖ₊₁, …, sₜ₋₁]
- context_actions: actions leading to those states [aₜ₋ₖ, aₜ₋ₖ₊₁, …, aₜ₋₁]
- target_states: future states to predict [sₜ, sₜ₊₁, …, sₜ₊ₘ]
- target_actions: actions in target window [aₜ, …]
"""

from dataclasses import dataclass
from typing import Optional, Tuple, Dict, List
import torch
import torch.utils.data
import numpy as np
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class JEPATrajectoryBatch:
    """Batch data structure for JEPA training."""
    
    context_states: torch.Tensor  # [batch_size, context_length, state_dim]
    context_actions: torch.Tensor  # [batch_size, context_length, action_dim]
    target_states: torch.Tensor  # [batch_size, target_length, state_dim]
    target_actions: Optional[torch.Tensor] = None  # [batch_size, target_length, action_dim]
    episode_indices: Optional[torch.Tensor] = None  # [batch_size] - which episode each sample comes from


class JEPAAntMazeDataset(torch.utils.data.Dataset):
    """
    Dataset for JEPA training on ant-maze offline RL trajectories.
    
    Loads flattened trajectories from OGBench and groups them by episode.
    For each trajectory, extracts:
    - context window: past K steps (context_length)
    - target window: next M steps (target_length)
    
    This ensures that context and target don't overlap and maintain temporal order.
    """
    
    def __init__(
        self,
        states: np.ndarray,  # [N, state_dim]
        actions: np.ndarray,  # [N, action_dim]
        episode_ids: Optional[np.ndarray] = None,  # [N] - episode index for each transition
        context_length: int = 8,  # K: past steps
        target_length: int = 8,  # M: future steps
        stride: int = 1,  # stride for sampling windows
    ):
        """
        Args:
            states: Array of shape [N, state_dim] containing state vectors
            actions: Array of shape [N, action_dim] containing action vectors
            episode_ids: Array of shape [N] with episode indices. If None, treats all as one trajectory.
            context_length: Number of past steps (K)
            target_length: Number of future steps (M)
            stride: Stride for sampling valid windows within episodes
        """
        self.states = torch.FloatTensor(states)
        self.actions = torch.FloatTensor(actions)
        self.context_length = context_length
        self.target_length = target_length
        self.stride = stride
        
        assert len(self.states) == len(self.actions), \
            "States and actions must have same length"
        assert context_length > 0 and target_length > 0, \
            "Both context_length and target_length must be positive"
        
        # Handle episode grouping
        if episode_ids is None:
            # Treat entire dataset as single trajectory
            episode_ids = np.zeros(len(states), dtype=np.int64)
        
        self.episode_ids = episode_ids
        
        # Group transitions by episode
        self._build_episode_indices()
    
    def _build_episode_indices(self):
        """Build mapping from episode ID to list of valid sample indices."""
        # Find episode boundaries by detecting where episode_id changes
        self.episodes = {}
        
        if len(self.episode_ids) == 0:
            return
        
        # Group indices by episode ID
        episode_indices = defaultdict(list)
        for i in range(len(self.episode_ids)):
            episode_indices[self.episode_ids[i]].append(i)
        
        # Convert to start/end ranges for each episode
        for ep_id in sorted(episode_indices.keys()):
            indices = episode_indices[ep_id]
            start = indices[0]
            end = indices[-1] + 1  # +1 to make it exclusive upper bound
            self.episodes[ep_id] = (start, end)
        
        # Build valid sample indices
        # A valid sample needs: context_length + target_length steps
        # We want to sample from the middle of the episode, avoiding boundary issues
        self.valid_indices = []
        self.sample_to_episode = []
        
        for ep_id, (start, end) in self.episodes.items():
            ep_length = end - start
            # Need at least context_length + target_length transitions
            min_length = self.context_length + self.target_length
            
            if ep_length < min_length:
                logger.warning(
                    f"Episode {ep_id} too short ({ep_length} < {min_length}), skipping"
                )
                continue
            
            # Generate valid starting indices within episode
            # start_idx should be at least context_length into the episode to have enough past
            # and at most at (end - target_length) to have enough future
            valid_start = start + self.context_length
            valid_end = end - self.target_length
            
            for i in range(valid_start, valid_end, self.stride):
                self.valid_indices.append(i)
                self.sample_to_episode.append(ep_id)
    
    def __len__(self) -> int:
        return len(self.valid_indices)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns a JEPA training sample with context and target windows.
        
        For a starting index t:
        - context: [t - context_length, ..., t - 1]  (K steps before current)
        - target: [t, t + 1, ..., t + target_length - 1]  (M future steps)
        
        Note: Actions are aligned with state transitions:
        - action[i] is the action that took us from state[i] to state[i+1]
        
        Returns:
            Dict containing:
                - context_states: [context_length, state_dim]
                - context_actions: [context_length, action_dim]
                - target_states: [target_length, state_dim]
                - target_actions: [target_length, action_dim] (optional)
                - episode_id: scalar episode identifier
        """
        start_idx = self.valid_indices[idx]
        ep_id = self.sample_to_episode[idx]
        
        # Context window: [t - context_length, ..., t - 1]
        # We need states from (start_idx - context_length) to (start_idx - 1)
        # and corresponding actions
        context_start = start_idx - self.context_length
        context_end = start_idx
        
        # Target window: [t, t + 1, ..., t + target_length - 1]
        # We need states from start_idx to (start_idx + target_length - 1)
        target_start = start_idx
        target_end = start_idx + self.target_length
        
        # Extract context
        context_states = self.states[context_start:context_end]  # [K, state_dim]
        # Actions: action[i] transitions from state[i] to state[i+1]
        # So for context states, we need actions[context_start:context_end]
        context_actions = self.actions[context_start:context_end]  # [K, action_dim]
        
        # Extract target
        target_states = self.states[target_start:target_end]  # [M, state_dim]
        target_actions = self.actions[target_start:target_end]  # [M, action_dim]
        
        return {
            "context_states": context_states,
            "context_actions": context_actions,
            "target_states": target_states,
            "target_actions": target_actions,
            "episode_id": torch.tensor(ep_id, dtype=torch.long),
        }


def load_ogbench_antmaze(
    env_name: str = "antmaze-large-navigate-v0",
    cache_dir: str = "./data",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load ant-maze dataset from OGBench.
    
    Downloads and caches the dataset automatically.
    
    Args:
        env_name: OGBench environment name (e.g., "antmaze-large-navigate-v0")
        cache_dir: Directory to cache downloaded data
    
    Returns:
        (states, actions, episode_ids):
            - states: [N, state_dim] - state vectors
            - actions: [N, action_dim] - action vectors
            - episode_ids: [N] - episode index for each transition
    
    Raises:
        ImportError: If ogbench is not installed
    """
    try:
        import ogbench
    except ImportError:
        raise ImportError(
            "ogbench not installed. Install with: pip install ogbench"
        )
    
    logger.info(f"Loading OGBench dataset: {env_name}")
    
    # Create environment and load datasets
    env, train_dataset, val_dataset = ogbench.make_env_and_datasets(env_name)
    
    # Extract arrays from dataset
    states = train_dataset["observations"]  # [N, state_dim]
    actions = train_dataset["actions"]  # [N, action_dim]
    
    logger.info(f"Loaded states shape: {states.shape}")
    logger.info(f"Loaded actions shape: {actions.shape}")
    
    # Extract episode IDs or create them
    if "episode_id" in train_dataset:
        episode_ids = train_dataset["episode_id"]
    elif "terminals" in train_dataset:
        # Reconstruct episode IDs from terminal flags
        terminals = train_dataset["terminals"]
        episode_ids = np.zeros(len(states), dtype=np.int64)
        ep_idx = 0
        for i in range(len(terminals)):
            episode_ids[i] = ep_idx
            if terminals[i]:
                ep_idx += 1
    else:
        # Fallback: assume episode_length from env
        episode_length = getattr(env, "episode_length", 1000)
        episode_ids = np.arange(len(states)) // episode_length
        logger.warning(
            f"No episode_id or terminals found. Using episode_length={episode_length}"
        )
    
    logger.info(f"Number of episodes: {len(np.unique(episode_ids))}")
    
    return states, actions, episode_ids


def create_jepa_dataset(
    states: np.ndarray,
    actions: np.ndarray,
    episode_ids: Optional[np.ndarray] = None,
    context_length: int = 8,
    target_length: int = 8,
    train_ratio: float = 0.8,
    train: bool = True,
    stride: int = 1,
) -> JEPAAntMazeDataset:
    """
    Create a JEPA training dataset with train/val split.
    
    Splits data at episode level to avoid data leakage.
    
    Args:
        states: State vectors [N, state_dim]
        actions: Action vectors [N, action_dim]
        episode_ids: Episode indices [N]. If None, treats all as one trajectory.
        context_length: Number of past steps
        target_length: Number of future steps
        train_ratio: Fraction of episodes for training
        train: Whether to return train or validation split
        stride: Stride for sampling valid windows
    
    Returns:
        JEPAAntMazeDataset instance
    """
    if episode_ids is None:
        episode_ids = np.zeros(len(states), dtype=np.int64)
    
    # Get unique episodes and split them
    unique_episodes = np.unique(episode_ids)
    n_train_episodes = int(len(unique_episodes) * train_ratio)
    
    if train:
        train_episodes = unique_episodes[:n_train_episodes]
        mask = np.isin(episode_ids, train_episodes)
    else:
        val_episodes = unique_episodes[n_train_episodes:]
        mask = np.isin(episode_ids, val_episodes)
    
    # Filter to split
    states_split = states[mask]
    actions_split = actions[mask]
    episode_ids_split = episode_ids[mask]
    
    # Remap episode IDs to be consecutive (important for indexing)
    unique_ep_ids = np.unique(episode_ids_split)
    remap = {old_id: new_id for new_id, old_id in enumerate(unique_ep_ids)}
    episode_ids_split = np.array([remap[ep_id] for ep_id in episode_ids_split])
    
    logger.info(
        f"Created {'train' if train else 'val'} split: "
        f"{len(states_split)} transitions from {len(unique_ep_ids)} episodes"
    )
    
    return JEPAAntMazeDataset(
        states=states_split,
        actions=actions_split,
        episode_ids=episode_ids_split,
        context_length=context_length,
        target_length=target_length,
        stride=stride,
    )


def create_jepa_dataloader(
    dataset: JEPAAntMazeDataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> torch.utils.data.DataLoader:
    """
    Create a DataLoader for JEPA training.
    
    Args:
        dataset: JEPAAntMazeDataset instance
        batch_size: Batch size
        shuffle: Whether to shuffle
        num_workers: Number of data loading workers
        pin_memory: Whether to pin memory for GPU transfer
    
    Returns:
        DataLoader
    """
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_jepa_batch,
    )


def collate_jepa_batch(batch: List[Dict[str, torch.Tensor]]) -> JEPATrajectoryBatch:
    """
    Collate function for JEPA training batches.
    
    Stacks all tensors across batch dimension.
    
    Args:
        batch: List of samples from JEPAAntMazeDataset
    
    Returns:
        JEPATrajectoryBatch with stacked tensors
    """
    context_states = torch.stack([item["context_states"] for item in batch])
    context_actions = torch.stack([item["context_actions"] for item in batch])
    target_states = torch.stack([item["target_states"] for item in batch])
    target_actions = torch.stack([item["target_actions"] for item in batch])
    episode_ids = torch.stack([item["episode_id"] for item in batch])
    
    return JEPATrajectoryBatch(
        context_states=context_states,
        context_actions=context_actions,
        target_states=target_states,
        target_actions=target_actions,
        episode_indices=episode_ids,
    )


class AntMazeJEPADataModule:
    """
    Convenience wrapper for loading and preparing ant-maze data for JEPA training.
    
    Handles downloading, caching, splitting, and creating dataloaders.
    """
    
    def __init__(
        self,
        env_name: str = "antmaze-large-navigate-v0",
        cache_dir: str = "./data",
        context_length: int = 8,
        target_length: int = 8,
        train_batch_size: int = 32,
        val_batch_size: int = 64,
        num_workers: int = 4,
        train_ratio: float = 0.8,
        stride: int = 1,
    ):
        """
        Args:
            env_name: OGBench environment name
            cache_dir: Directory for caching data
            context_length: Number of past steps
            target_length: Number of future steps
            train_batch_size: Training batch size
            val_batch_size: Validation batch size
            num_workers: Number of data loading workers
            train_ratio: Fraction of episodes for training
            stride: Stride for sampling valid windows
        """
        self.env_name = env_name
        self.cache_dir = cache_dir
        self.context_length = context_length
        self.target_length = target_length
        self.train_batch_size = train_batch_size
        self.val_batch_size = val_batch_size
        self.num_workers = num_workers
        self.train_ratio = train_ratio
        self.stride = stride
        
        self.train_dataset = None
        self.val_dataset = None
        self.train_loader = None
        self.val_loader = None
        self.state_dim = None
        self.action_dim = None
    
    def setup(self):
        """Load data and create datasets/dataloaders."""
        # Load from OGBench
        states, actions, episode_ids = load_ogbench_antmaze(
            env_name=self.env_name,
            cache_dir=self.cache_dir,
        )
        
        self.state_dim = states.shape[1]
        self.action_dim = actions.shape[1]
        
        logger.info(f"State dimension: {self.state_dim}")
        logger.info(f"Action dimension: {self.action_dim}")
        
        # Create train and val datasets
        self.train_dataset = create_jepa_dataset(
            states=states,
            actions=actions,
            episode_ids=episode_ids,
            context_length=self.context_length,
            target_length=self.target_length,
            train_ratio=self.train_ratio,
            train=True,
            stride=self.stride,
        )
        
        self.val_dataset = create_jepa_dataset(
            states=states,
            actions=actions,
            episode_ids=episode_ids,
            context_length=self.context_length,
            target_length=self.target_length,
            train_ratio=self.train_ratio,
            train=False,
            stride=self.stride,
        )
        
        # Create dataloaders
        self.train_loader = create_jepa_dataloader(
            dataset=self.train_dataset,
            batch_size=self.train_batch_size,
            shuffle=True,
            num_workers=self.num_workers,
        )
        
        self.val_loader = create_jepa_dataloader(
            dataset=self.val_dataset,
            batch_size=self.val_batch_size,
            shuffle=False,
            num_workers=self.num_workers,
        )
    
    def get_train_dataloader(self) -> torch.utils.data.DataLoader:
        """Get training dataloader."""
        if self.train_loader is None:
            self.setup()
        return self.train_loader
    
    def get_val_dataloader(self) -> torch.utils.data.DataLoader:
        """Get validation dataloader."""
        if self.val_loader is None:
            self.setup()
        return self.val_loader
    
    def get_dimensions(self) -> Tuple[int, int]:
        """Get (state_dim, action_dim)."""
        if self.state_dim is None:
            self.setup()
        return self.state_dim, self.action_dim
