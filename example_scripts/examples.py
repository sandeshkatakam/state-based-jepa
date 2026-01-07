"""
Usage examples for the JEPA ant-maze data loader.

Shows how to:
1. Load OGBench ant-maze data
2. Create JEPA training datasets
3. Use the data module for training
"""

import torch
from torch.utils.data import DataLoader
from data import (
    AntMazeJEPADataModule,
    create_jepa_dataset,
    create_jepa_dataloader,
    load_ogbench_antmaze,
)


def example_1_basic_loading():
    """
    Example 1: Basic loading with default settings.
    
    This shows the simplest way to get started - just create the data module
    and it handles everything automatically.
    """
    print("\n" + "="*70)
    print("Example 1: Basic Loading with Defaults")
    print("="*70)
    
    # Create the data module
    # This will download/cache the OGBench data automatically
    data_module = AntMazeJEPADataModule(
        env_name="antmaze-large-navigate-v0",
        cache_dir="./data",
        context_length=8,  # K: past steps
        target_length=8,   # M: future steps
        train_batch_size=32,
        val_batch_size=64,
    )
    
    # Setup loads the data
    data_module.setup()
    
    # Get dimensions for your model
    state_dim, action_dim = data_module.get_dimensions()
    print(f"\nState dimension: {state_dim}")
    print(f"Action dimension: {action_dim}")
    
    # Get dataloaders
    train_loader = data_module.get_train_dataloader()
    val_loader = data_module.get_val_dataloader()
    
    print(f"Train loader: {len(train_loader.dataset)} samples")
    print(f"Val loader: {len(val_loader.dataset)} samples")
    
    # Iterate through one batch to see the structure
    batch = next(iter(train_loader))
    print(f"\nBatch structure:")
    print(f"  context_states: {batch.context_states.shape} - past K states")
    print(f"  context_actions: {batch.context_actions.shape} - actions for past states")
    print(f"  target_states: {batch.target_states.shape} - future M states to predict")
    print(f"  target_actions: {batch.target_actions.shape} - actions in target window")
    print(f"  episode_indices: {batch.episode_indices.shape} - which episode each sample is from")


def example_2_custom_configuration():
    """
    Example 2: Custom configuration with different window sizes.
    
    Shows how to use different context/target lengths depending on your needs.
    """
    print("\n" + "="*70)
    print("Example 2: Custom Configuration")
    print("="*70)
    
    # You can adjust these based on your model capacity and computational budget
    configs = {
        "small": {
            "context_length": 4,
            "target_length": 4,
            "train_batch_size": 64,
        },
        "medium": {
            "context_length": 8,
            "target_length": 8,
            "train_batch_size": 32,
        },
        "large": {
            "context_length": 16,
            "target_length": 16,
            "train_batch_size": 16,
        }
    }
    
    for config_name, config_params in configs.items():
        data_module = AntMazeJEPADataModule(
            env_name="antmaze-large-navigate-v0",
            **config_params,
        )
        data_module.setup()
        
        train_size = len(data_module.get_train_dataloader().dataset)
        print(f"{config_name}: {config_params} → {train_size} train samples")


def example_3_manual_loading():
    """
    Example 3: Manual loading for fine-grained control.
    
    Shows how to load data step-by-step if you need more control.
    """
    print("\n" + "="*70)
    print("Example 3: Manual Loading")
    print("="*70)
    
    # Step 1: Load raw data from OGBench
    print("\n1. Loading OGBench data...")
    states, actions, episode_ids = load_ogbench_antmaze(
        env_name="antmaze-large-navigate-v0",
        cache_dir="./data",
    )
    print(f"   States: {states.shape}")
    print(f"   Actions: {actions.shape}")
    print(f"   Unique episodes: {len(set(episode_ids))}")
    
    # Step 2: Create train/val split
    print("\n2. Creating train/val datasets...")
    train_dataset = create_jepa_dataset(
        states=states,
        actions=actions,
        episode_ids=episode_ids,
        context_length=8,
        target_length=8,
        train_ratio=0.8,
        train=True,
        stride=1,  # Use stride=2 or stride=4 to reduce dataset size
    )
    
    val_dataset = create_jepa_dataset(
        states=states,
        actions=actions,
        episode_ids=episode_ids,
        context_length=8,
        target_length=8,
        train_ratio=0.8,
        train=False,
        stride=1,
    )
    
    print(f"   Train: {len(train_dataset)} samples")
    print(f"   Val: {len(val_dataset)} samples")
    
    # Step 3: Create dataloaders
    print("\n3. Creating dataloaders...")
    train_loader = create_jepa_dataloader(
        dataset=train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=4,  # Adjust based on your system
    )
    
    val_loader = create_jepa_dataloader(
        dataset=val_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=4,
    )
    
    print(f"   Dataloaders created")
    
    # Step 4: Inspect a sample
    print("\n4. Inspecting a sample...")
    sample = train_dataset[0]
    print(f"   context_states: {sample['context_states'].shape}")
    print(f"   context_actions: {sample['context_actions'].shape}")
    print(f"   target_states: {sample['target_states'].shape}")
    print(f"   target_actions: {sample['target_actions'].shape}")


def example_4_training_loop():
    """
    Example 4: How to use the data loader in a training loop.
    
    Shows the structure of how you would train a JEPA model.
    """
    print("\n" + "="*70)
    print("Example 4: Training Loop Structure")
    print("="*70)
    
    train_loader = None  # Would be data_module.get_train_dataloader() with real data
    state_dim, action_dim = 29, 8  # Ant-maze dimensions
    
    # Example training loop structure
    print(f"\nTraining loop pseudocode:")
    print("""
    # Initialize model
    encoder = MLPEncoder(state_dim=29, action_dim=8, latent_dim=128)
    predictor = GRUPredictor(latent_dim=128, action_dim=8)
    
    # Training loop
    for epoch in range(num_epochs):
        for batch_idx, batch in enumerate(train_loader):
            # batch.context_states: [B, K, state_dim]
            # batch.context_actions: [B, K, action_dim]
            # batch.target_states: [B, M, state_dim]
            # batch.target_actions: [B, M, action_dim]
            
            # Encode context
            context_features = torch.cat([
                batch.context_states,
                batch.context_actions,
            ], dim=-1)  # [B, K, state_dim + action_dim]
            
            context_latent = encoder(context_features)  # [B, K, latent_dim]
            
            # Predict target
            target_latent = predictor(
                context_latent,
                batch.context_actions,
                batch.target_actions
            )  # [B, M, latent_dim]
            
            # Encode target states
            target_features = torch.cat([
                batch.target_states,
                batch.target_actions,
            ], dim=-1)
            target_latent_true = encoder(target_features)  # [B, M, latent_dim]
            
            # Compute prediction loss (e.g., MSE)
            loss = ((target_latent - target_latent_true) ** 2).mean()
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    """)
    
    print("\nKey points:")
    print("- context_states and context_actions together represent the input")
    print("- target_states is what the model needs to predict (in latent space)")
    print("- The encoder processes states + actions together")
    print("- The predictor forecasts the latent representation of future states")


def example_5_data_inspection():
    """
    Example 5: Inspect and visualize data statistics.
    """
    print("\n" + "="*70)
    print("Example 5: Data Inspection")
    print("="*70)
    
    data_module = AntMazeJEPADataModule(
        env_name="antmaze-large-navigate-v0",
    )
    data_module.setup()
    
    train_loader = data_module.get_train_dataloader()
    
    # Collect statistics
    all_context_states = []
    all_context_actions = []
    all_target_states = []
    
    print("\nComputing data statistics from first 100 batches...")
    for batch_idx, batch in enumerate(train_loader):
        if batch_idx >= 100:
            break
        
        all_context_states.append(batch.context_states)
        all_context_actions.append(batch.context_actions)
        all_target_states.append(batch.target_states)
    
    # Concatenate and compute statistics
    context_states = torch.cat(all_context_states, dim=0)
    context_actions = torch.cat(all_context_actions, dim=0)
    target_states = torch.cat(all_target_states, dim=0)
    
    print(f"\nContext states statistics:")
    print(f"  Mean: {context_states.mean(dim=(0,1))[:3]}... (first 3 dims)")
    print(f"  Std: {context_states.std(dim=(0,1))[:3]}... (first 3 dims)")
    print(f"  Min: {context_states.min():.4f}")
    print(f"  Max: {context_states.max():.4f}")
    
    print(f"\nContext actions statistics:")
    print(f"  Mean: {context_actions.mean(dim=(0,1))}")
    print(f"  Std: {context_actions.std(dim=(0,1))}")
    print(f"  Min: {context_actions.min():.4f}")
    print(f"  Max: {context_actions.max():.4f}")
    
    print(f"\nTarget states statistics:")
    print(f"  Mean: {target_states.mean(dim=(0,1))[:3]}... (first 3 dims)")
    print(f"  Std: {target_states.std(dim=(0,1))[:3]}... (first 3 dims)")


if __name__ == "__main__":
    print("\n" + "█"*70)
    print("JEPA Ant-Maze Data Loader - Usage Examples")
    print("█"*70)
    
    # Note: Examples 1-5 require ogbench to be installed
    # For testing purposes, comment out examples that require actual data download
    
    # Uncomment to run examples:
    # example_1_basic_loading()
    # example_2_custom_configuration()
    # example_3_manual_loading()
    # example_4_training_loop()
    # example_5_data_inspection()
    
    print("\n" + "="*70)
    print("To run examples, uncomment them in the main block")
    print("and install ogbench: pip install ogbench")
    print("="*70 + "\n")
    
    # Print synthetic example that always works
    print("\nRunning synthetic example with test data...")
    example_4_training_loop()
