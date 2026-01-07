"""
Test suite for JEPA ant-maze data loader.

Tests the data loading, formatting, and batching for JEPA training.
"""

import unittest
import numpy as np
import torch
from typing import Tuple
import tempfile
import os

from data import (
    JEPAAntMazeDataset,
    JEPATrajectoryBatch,
    create_jepa_dataset,
    create_jepa_dataloader,
    collate_jepa_batch,
)


def create_synthetic_data(
    num_transitions: int = 1000,
    state_dim: int = 29,
    action_dim: int = 8,
    num_episodes: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create synthetic ant-maze trajectory data for testing.
    
    Args:
        num_transitions: Total number of transitions
        state_dim: Dimension of state vectors
        action_dim: Dimension of action vectors
        num_episodes: Number of episodes
    
    Returns:
        (states, actions, episode_ids)
    """
    # Create synthetic states and actions
    states = np.random.randn(num_transitions, state_dim).astype(np.float32)
    actions = np.random.randn(num_transitions, action_dim).astype(np.float32)
    
    # Create episode IDs
    transitions_per_episode = num_transitions // num_episodes
    episode_ids = np.repeat(
        np.arange(num_episodes),
        transitions_per_episode
    )
    
    # Handle remainder
    if len(episode_ids) < num_transitions:
        episode_ids = np.concatenate([
            episode_ids,
            np.full(num_transitions - len(episode_ids), num_episodes - 1)
        ])
    
    episode_ids = episode_ids[:num_transitions]
    
    return states, actions, episode_ids


class TestJEPAAntMazeDataset(unittest.TestCase):
    """Test JEPAAntMazeDataset class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.state_dim = 29
        self.action_dim = 8
        self.context_length = 8
        self.target_length = 8
        
        # Create synthetic data
        self.states, self.actions, self.episode_ids = create_synthetic_data(
            num_transitions=2000,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            num_episodes=20,
        )
    
    def test_dataset_creation(self):
        """Test basic dataset creation."""
        dataset = JEPAAntMazeDataset(
            states=self.states,
            actions=self.actions,
            episode_ids=self.episode_ids,
            context_length=self.context_length,
            target_length=self.target_length,
        )
        
        # Check that dataset is not empty
        self.assertGreater(len(dataset), 0)
        print(f"✓ Dataset created with {len(dataset)} samples")
    
    def test_sample_shape(self):
        """Test that samples have correct shapes."""
        dataset = JEPAAntMazeDataset(
            states=self.states,
            actions=self.actions,
            episode_ids=self.episode_ids,
            context_length=self.context_length,
            target_length=self.target_length,
        )
        
        # Get a sample
        sample = dataset[0]
        
        # Check context shapes
        self.assertEqual(sample["context_states"].shape, (self.context_length, self.state_dim))
        self.assertEqual(sample["context_actions"].shape, (self.context_length, self.action_dim))
        
        # Check target shapes
        self.assertEqual(sample["target_states"].shape, (self.target_length, self.state_dim))
        self.assertEqual(sample["target_actions"].shape, (self.target_length, self.action_dim))
        
        # Check episode_id is scalar
        self.assertEqual(sample["episode_id"].shape, torch.Size([]))
        
        print(f"✓ Sample shapes correct:")
        print(f"  context_states: {sample['context_states'].shape}")
        print(f"  context_actions: {sample['context_actions'].shape}")
        print(f"  target_states: {sample['target_states'].shape}")
        print(f"  target_actions: {sample['target_actions'].shape}")
    
    def test_temporal_order(self):
        """Test that context and target maintain temporal order without overlap."""
        dataset = JEPAAntMazeDataset(
            states=self.states,
            actions=self.actions,
            episode_ids=self.episode_ids,
            context_length=self.context_length,
            target_length=self.target_length,
        )
        
        sample = dataset[0]
        
        # Get the actual indices used
        start_idx = dataset.valid_indices[0]
        context_start = start_idx - self.context_length
        target_end = start_idx + self.target_length
        
        # Verify temporal continuity
        # Context states should be contiguous in the original data
        assert np.allclose(
            sample["context_states"][0].numpy(),
            self.states[context_start]
        ), "Context start mismatch"
        
        # Target states should follow context without gap
        assert np.allclose(
            sample["target_states"][0].numpy(),
            self.states[start_idx]
        ), "Target start should be right after context"
        
        print("✓ Temporal order and continuity verified")
    
    def test_dataloader_batching(self):
        """Test batching with DataLoader."""
        dataset = JEPAAntMazeDataset(
            states=self.states,
            actions=self.actions,
            episode_ids=self.episode_ids,
            context_length=self.context_length,
            target_length=self.target_length,
        )
        
        dataloader = create_jepa_dataloader(
            dataset=dataset,
            batch_size=16,
            shuffle=True,
            num_workers=0,
        )
        
        # Get one batch
        batch = next(iter(dataloader))
        
        # Check batch is JEPATrajectoryBatch
        self.assertIsInstance(batch, JEPATrajectoryBatch)
        
        # Check batch shapes
        self.assertEqual(batch.context_states.shape[0], 16)  # batch size
        self.assertEqual(batch.context_states.shape[1], self.context_length)
        self.assertEqual(batch.context_states.shape[2], self.state_dim)
        
        self.assertEqual(batch.target_states.shape[0], 16)
        self.assertEqual(batch.target_states.shape[1], self.target_length)
        self.assertEqual(batch.target_states.shape[2], self.state_dim)
        
        print(f"✓ Batch shapes correct:")
        print(f"  context_states: {batch.context_states.shape}")
        print(f"  context_actions: {batch.context_actions.shape}")
        print(f"  target_states: {batch.target_states.shape}")
        print(f"  target_actions: {batch.target_actions.shape}")
        print(f"  episode_indices: {batch.episode_indices.shape}")
    
    def test_episode_separation(self):
        """Test that dataset respects episode boundaries."""
        dataset = JEPAAntMazeDataset(
            states=self.states,
            actions=self.actions,
            episode_ids=self.episode_ids,
            context_length=self.context_length,
            target_length=self.target_length,
        )
        
        # Check that no sample spans across episode boundaries
        for i in range(min(100, len(dataset))):
            sample = dataset[i]
            ep_id = sample["episode_id"].item()
            start_idx = dataset.valid_indices[i]
            
            # All states in context and target should be from same episode
            context_indices = range(start_idx - self.context_length, start_idx)
            target_indices = range(start_idx, start_idx + self.target_length)
            
            for idx in list(context_indices) + list(target_indices):
                self.assertEqual(self.episode_ids[idx], ep_id)
        
        print(f"✓ Episode boundaries respected across 100 samples")
    
    def test_train_val_split(self):
        """Test train/val dataset split."""
        train_dataset = create_jepa_dataset(
            states=self.states,
            actions=self.actions,
            episode_ids=self.episode_ids,
            context_length=self.context_length,
            target_length=self.target_length,
            train_ratio=0.8,
            train=True,
        )
        
        val_dataset = create_jepa_dataset(
            states=self.states,
            actions=self.actions,
            episode_ids=self.episode_ids,
            context_length=self.context_length,
            target_length=self.target_length,
            train_ratio=0.8,
            train=False,
        )
        
        # Both should have samples
        self.assertGreater(len(train_dataset), 0)
        self.assertGreater(len(val_dataset), 0)
        
        # Train should be larger (80% vs 20%)
        self.assertGreater(len(train_dataset), len(val_dataset))
        
        print(f"✓ Train/val split successful:")
        print(f"  Train samples: {len(train_dataset)}")
        print(f"  Val samples: {len(val_dataset)}")
        print(f"  Ratio: {len(train_dataset) / (len(train_dataset) + len(val_dataset)):.2%}")
    
    def test_stride_parameter(self):
        """Test that stride parameter reduces dataset size."""
        dataset_stride1 = JEPAAntMazeDataset(
            states=self.states,
            actions=self.actions,
            episode_ids=self.episode_ids,
            context_length=self.context_length,
            target_length=self.target_length,
            stride=1,
        )
        
        dataset_stride4 = JEPAAntMazeDataset(
            states=self.states,
            actions=self.actions,
            episode_ids=self.episode_ids,
            context_length=self.context_length,
            target_length=self.target_length,
            stride=4,
        )
        
        self.assertGreater(len(dataset_stride1), len(dataset_stride4))
        
        # Ratio should be approximately stride
        ratio = len(dataset_stride1) / len(dataset_stride4)
        self.assertAlmostEqual(ratio, 4.0, delta=0.5)
        
        print(f"✓ Stride parameter working:")
        print(f"  Stride 1: {len(dataset_stride1)} samples")
        print(f"  Stride 4: {len(dataset_stride4)} samples")
        print(f"  Ratio: {ratio:.2f}x")


class TestDataIntegration(unittest.TestCase):
    """Integration tests for full data pipeline."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.state_dim = 29
        self.action_dim = 8
        self.context_length = 8
        self.target_length = 8
        
        self.states, self.actions, self.episode_ids = create_synthetic_data(
            num_transitions=2000,
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            num_episodes=20,
        )
    
    def test_end_to_end_pipeline(self):
        """Test complete pipeline from raw data to batched tensors."""
        # Create datasets
        train_dataset = create_jepa_dataset(
            states=self.states,
            actions=self.actions,
            episode_ids=self.episode_ids,
            context_length=self.context_length,
            target_length=self.target_length,
            train_ratio=0.8,
            train=True,
        )
        
        # Create dataloader
        dataloader = create_jepa_dataloader(
            dataset=train_dataset,
            batch_size=32,
            shuffle=True,
            num_workers=0,
        )
        
        # Iterate through a few batches
        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= 3:  # Just test first 3 batches
                break
            
            # Verify batch structure
            self.assertIsInstance(batch, JEPATrajectoryBatch)
            
            # Verify all tensors are on CPU (or can be moved to device)
            self.assertTrue(torch.is_tensor(batch.context_states))
            self.assertTrue(torch.is_tensor(batch.target_states))
            
            # Verify data types
            self.assertEqual(batch.context_states.dtype, torch.float32)
            self.assertEqual(batch.target_states.dtype, torch.float32)
        
        print(f"✓ End-to-end pipeline successful (processed 3 batches)")
    
    def test_data_normalization_ready(self):
        """
        Test that data is in a format ready for normalization.
        
        This is important for training - we can normalize before feeding to encoder.
        """
        dataset = JEPAAntMazeDataset(
            states=self.states,
            actions=self.actions,
            episode_ids=self.episode_ids,
            context_length=self.context_length,
            target_length=self.target_length,
        )
        
        # Get a few samples and compute statistics
        samples = [dataset[i] for i in range(min(100, len(dataset)))]
        
        all_states = torch.cat([s["context_states"] for s in samples] + 
                               [s["target_states"] for s in samples])
        all_actions = torch.cat([s["context_actions"] for s in samples] + 
                                [s["target_actions"] for s in samples])
        
        # Compute statistics
        state_mean = all_states.mean(dim=0)
        state_std = all_states.std(dim=0)
        action_mean = all_actions.mean(dim=0)
        action_std = all_actions.std(dim=0)
        
        # Verify statistics are reasonable (non-zero std)
        self.assertTrue((state_std > 0).all())
        self.assertTrue((action_std > 0).all())
        
        print(f"✓ Data normalization ready:")
        print(f"  State mean: {state_mean.abs().max():.4f}, std: {state_std.min():.4f}-{state_std.max():.4f}")
        print(f"  Action mean: {action_mean.abs().max():.4f}, std: {action_std.min():.4f}-{action_std.max():.4f}")


def run_tests_with_summary():
    """Run all tests and print summary."""
    print("\n" + "="*70)
    print("JEPA Ant-Maze Data Loader Tests")
    print("="*70 + "\n")
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestJEPAAntMazeDataset))
    suite.addTests(loader.loadTestsFromTestCase(TestDataIntegration))
    
    # Run tests with verbose output
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "="*70)
    print("Test Summary")
    print("="*70)
    print(f"Tests run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    if result.wasSuccessful():
        print("\n✓ All tests passed! Data loader is working correctly.")
    else:
        print("\n✗ Some tests failed. Please review the output above.")
    
    print("="*70 + "\n")
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests_with_summary()
    exit(0 if success else 1)
