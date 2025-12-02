import numpy as np
import matplotlib.pyplot as plt
import time
from typing import Dict, List, Tuple
import tracemalloc
from collections import defaultdict


class ExperimentTracker:
    """Track and store experimental results"""

    def __init__(self):
        self.results = defaultdict(lambda: defaultdict(list))

    def log(self, optimizer_name: str, metric: str, value):
        """Log a metric value"""
        self.results[optimizer_name][metric].append(value)

    def get_results(self, optimizer_name: str = None) -> Dict:
        """Get results for specific optimizer or all"""
        if optimizer_name:
            return dict(self.results[optimizer_name])
        return dict(self.results)

    def summary(self) -> Dict:
        """Get summary statistics"""
        summary = {}
        for opt_name, metrics in self.results.items():
            summary[opt_name] = {
                'final_train_loss': metrics['train_loss'][-1],
                'final_test_loss': metrics['test_loss'][-1],
                'final_test_acc': metrics['test_acc'][-1],
                'best_test_acc': max(metrics['test_acc']),
                'convergence_epoch': self._find_convergence(metrics['test_loss']),
                'avg_epoch_time': np.mean(metrics['epoch_time']),
                'total_time': sum(metrics['epoch_time']),
            }
        return summary

    def _find_convergence(self, losses: List[float],
                          window: int = 50,
                          threshold: float = 1e-4) -> int:
        """Find epoch where loss converged (stabilized)"""
        if len(losses) < window:
            return len(losses)

        for i in range(window, len(losses)):
            recent = losses[i - window:i]
            if np.std(recent) < threshold:
                return i
        return len(losses)


def modified_train_with_optimizer(model,
                                  A_hat,
                                  X,
                                  y_true,
                                  optimizer,
                                  optimizer_name: str,
                                  train_nodes,
                                  test_nodes,
                                  tracker: ExperimentTracker,
                                  num_epochs: int = 5000,
                                  early_stopping_patience: int = 200,
                                  verbose: bool = True):
    """
    Modified training function compatible with modern optimizers

    Integrates the OptimizerWrapper with existing GNN training loop
    """
    best_test_loss = float('inf')
    patience_counter = 0

    for epoch in range(num_epochs):
        start_time = time.time()

        # Forward pass
        y_pred = model.forward_pass(A_hat, X)

        # Initialize optimizer with predictions
        optimizer(y_pred, y_true, train_nodes)

        # Backward pass through all layers
        for layer_idx in reversed(range(len(model.layers))):
            layer = model.layers[layer_idx]

            if hasattr(layer, 'backward_pass'):
                # Get gradient from backward pass
                if layer_idx == len(model.layers) - 1:
                    # Softmax layer
                    gradient = layer.backward_pass(optimizer, need_update=False)[0]
                else:
                    # GNN layer
                    gradient = layer.backward_pass(optimizer, need_update=False)

                # Update weights using optimizer
                optimizer.backward_and_update(layer, layer_idx, gradient)

        # Calculate metrics
        train_loss = compute_loss(y_pred, y_true, train_nodes)
        test_loss = compute_loss(y_pred, y_true, test_nodes)
        test_acc = compute_accuracy(y_pred, y_true, test_nodes)

        epoch_time = time.time() - start_time

        # Log metrics
        tracker.log(optimizer_name, 'train_loss', train_loss)
        tracker.log(optimizer_name, 'test_loss', test_loss)
        tracker.log(optimizer_name, 'test_acc', test_acc)
        tracker.log(optimizer_name, 'epoch_time', epoch_time)
        tracker.log(optimizer_name, 'epoch', epoch)

        # Early stopping
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= early_stopping_patience:
            if verbose:
                print(f"  Early stopping at epoch {epoch + 1}")
            break

        # Verbose output
        if verbose and (epoch % 100 == 0 or epoch == num_epochs - 1):
            print(f"  Epoch {epoch + 1:5d} | Train Loss: {train_loss:.4f} | "
                  f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f} | "
                  f"Time: {epoch_time:.4f}s")

    return tracker


def compute_loss(y_pred: np.ndarray,
                 y_true: np.ndarray,
                 indices: np.ndarray) -> float:
    """Compute cross-entropy loss on specified indices"""
    return -np.mean(np.sum(y_true[indices] *
                           np.log(y_pred[indices] + 1e-9), axis=1))


def compute_accuracy(y_pred: np.ndarray,
                     y_true: np.ndarray,
                     indices: np.ndarray) -> float:
    """Compute classification accuracy on specified indices"""
    pred_labels = np.argmax(y_pred[indices], axis=1)
    true_labels = np.argmax(y_true[indices], axis=1)
    return np.mean(pred_labels == true_labels)


def run_single_experiment(model_class,
                          model_params: Dict,
                          optimizer_config: Dict,
                          data: Dict,
                          experiment_name: str,
                          tracker: ExperimentTracker,
                          num_runs: int = 3,
                          verbose: bool = True):
    """
    Run a single experiment with multiple random seeds

    Args:
        model_class: GNN class to instantiate
        model_params: Parameters for model initialization
        optimizer_config: Dict with 'name' and optimizer parameters
        data: Dict with A_hat, X, labels, train_nodes, test_nodes
        experiment_name: Name for this experiment
        tracker: ExperimentTracker instance
        num_runs: Number of random seeds to average over
        verbose: Print progress
    """
    if verbose:
        print(f"\n{'=' * 60}")
        print(f"Running: {experiment_name}")
        print(f"Optimizer: {optimizer_config['name']}")
        print(f"{'=' * 60}")

    for run in range(num_runs):
        if verbose:
            print(f"\nRun {run + 1}/{num_runs}")

        # Set seed for reproducibility
        np.random.seed(100 + run)

        # Create fresh model
        model = model_class(**model_params)

        # Create optimizer
        from modern_optimizers import create_optimizer
        optimizer = create_optimizer(
            optimizer_config['name'],
            optimizer_config['learning_rate'],
            optimizer_config['weight_decay'],
            model,
            **optimizer_config.get('extra_params', {})
        )

        # Track memory before training
        tracemalloc.start()

        # Train
        modified_train_with_optimizer(
            model=model,
            A_hat=data['A_hat'],
            X=data['X'],
            y_true=data['labels'],
            optimizer=optimizer,
            optimizer_name=f"{experiment_name}_run{run}",
            train_nodes=data['train_nodes'],
            test_nodes=data['test_nodes'],
            tracker=tracker,
            num_epochs=optimizer_config.get('num_epochs', 5000),
            early_stopping_patience=optimizer_config.get('patience', 200),
            verbose=verbose
        )

        # Track memory after training
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tracker.log(f"{experiment_name}_run{run}", 'peak_memory_mb',
                    peak / 1024 / 1024)

    return tracker


def plot_convergence_comparison(tracker: ExperimentTracker,
                                optimizer_names: List[str],
                                save_path: str = None):
    """Plot training curves comparing different optimizers"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Plot 1: Train Loss
    ax = axes[0, 0]
    for opt_name in optimizer_names:
        results = tracker.get_results(opt_name)
        if 'train_loss' in results:
            ax.plot(results['epoch'], results['train_loss'],
                    label=opt_name, linewidth=2, alpha=0.8)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Training Loss')
    ax.set_title('Training Loss Convergence')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: Test Loss
    ax = axes[0, 1]
    for opt_name in optimizer_names:
        results = tracker.get_results(opt_name)
        if 'test_loss' in results:
            ax.plot(results['epoch'], results['test_loss'],
                    label=opt_name, linewidth=2, alpha=0.8)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Test Loss')
    ax.set_title('Test Loss Convergence')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 3: Test Accuracy
    ax = axes[1, 0]
    for opt_name in optimizer_names:
        results = tracker.get_results(opt_name)
        if 'test_acc' in results:
            ax.plot(results['epoch'], results['test_acc'],
                    label=opt_name, linewidth=2, alpha=0.8)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Test Accuracy')
    ax.set_title('Test Accuracy Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])

    # Plot 4: Training Speed (Time per Epoch)
    ax = axes[1, 1]
    epoch_times = []
    labels = []
    for opt_name in optimizer_names:
        results = tracker.get_results(opt_name)
        if 'epoch_time' in results:
            epoch_times.append(results['epoch_time'])
            labels.append(opt_name)

    if epoch_times:
        bp = ax.boxplot(epoch_times, labels=labels, patch_artist=True)
        for patch in bp['boxes']:
            patch.set_facecolor('lightblue')
        ax.set_ylabel('Time per Epoch (seconds)')
        ax.set_title('Training Speed Comparison')
        ax.grid(True, alpha=0.3, axis='y')
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_hyperparameter_sensitivity(results_grid: Dict[str, Dict],
                                    hyperparam_name: str,
                                    save_path: str = None):
    """
    Plot how performance varies with hyperparameter values

    Args:
        results_grid: Dict mapping hyperparam_value -> summary_dict
        hyperparam_name: Name of the hyperparameter being varied
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    values = sorted(results_grid.keys())

    # Metrics to plot
    metrics = ['final_test_acc', 'convergence_epoch', 'total_time']
    titles = ['Final Test Accuracy', 'Convergence Epoch', 'Total Training Time (s)']
    ylabels = ['Accuracy', 'Epoch', 'Time (seconds)']

    for idx, (metric, title, ylabel) in enumerate(zip(metrics, titles, ylabels)):
        ax = axes[idx]

        metric_values = [results_grid[v][metric] for v in values]

        ax.plot(values, metric_values, 'o-', linewidth=2, markersize=8)
        ax.set_xlabel(hyperparam_name)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        # Add value labels
        for x, y in zip(values, metric_values):
            ax.annotate(f'{y:.3f}' if metric == 'final_test_acc' else f'{y:.0f}',
                        (x, y), textcoords="offset points",
                        xytext=(0, 10), ha='center', fontsize=9)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_memory_comparison(tracker: ExperimentTracker,
                           optimizer_names: List[str],
                           save_path: str = None):
    """Plot memory usage comparison"""
    fig, ax = plt.subplots(figsize=(10, 6))

    memory_data = []
    labels = []

    for opt_name in optimizer_names:
        results = tracker.get_results(opt_name)
        if 'peak_memory_mb' in results:
            memory_data.append(results['peak_memory_mb'])
            labels.append(opt_name)

    if memory_data:
        positions = np.arange(len(labels))
        means = [np.mean(mem) for mem in memory_data]
        stds = [np.std(mem) for mem in memory_data]

        bars = ax.bar(positions, means, yerr=stds, capsize=5,
                      alpha=0.7, color='steelblue')

        ax.set_ylabel('Peak Memory Usage (MB)')
        ax.set_title('Memory Consumption Comparison')
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.grid(True, alpha=0.3, axis='y')

        # Add value labels on bars
        for bar, mean in zip(bars, means):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height,
                    f'{mean:.1f} MB',
                    ha='center', va='bottom', fontsize=10)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def generate_comparison_table(tracker: ExperimentTracker,
                              optimizer_names: List[str]) -> str:
    """Generate a formatted comparison table"""
    summary = tracker.summary()

    # Header
    table = "\n" + "=" * 100 + "\n"
    table += f"{'Optimizer':<15} | {'Train Loss':<12} | {'Test Loss':<12} | "
    table += f"{'Test Acc':<12} | {'Conv. Epoch':<12} | {'Avg Time/Ep':<15} | {'Total Time':<12}\n"
    table += "=" * 100 + "\n"

    # Rows
    for opt_name in optimizer_names:
        if opt_name in summary:
            s = summary[opt_name]
            table += f"{opt_name:<15} | "
            table += f"{s['final_train_loss']:>11.4f} | "
            table += f"{s['final_test_loss']:>11.4f} | "
            table += f"{s['final_test_acc']:>11.4f} | "
            table += f"{s['convergence_epoch']:>11d} | "
            table += f"{s['avg_epoch_time']:>14.4f}s | "
            table += f"{s['total_time']:>11.2f}s\n"

    table += "=" * 100 + "\n"

    return table


def run_full_experiment_suite(model_class,
                              model_params: Dict,
                              data: Dict,
                              output_dir: str = './results'):
    """
    Run complete experimental suite comparing all optimizers

    This is the main entry point for running experiments.
    """
    import os
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 80)
    print("MODERN OPTIMIZER COMPARISON EXPERIMENTS")
    print("=" * 80)

    # Define optimizer configurations
    optimizer_configs = {
        'SGD': {
            'name': 'sgd',
            'learning_rate': 0.02,
            'weight_decay': 0.025,
            'num_epochs': 10000,
            'patience': 200
        },
        'MuP': {
            'name': 'mup',
            'learning_rate': 0.05,
            'weight_decay': 0.025,
            'extra_params': {
                'base_width': 128,
                'momentum': 0.9,
                'output_lr_mult': 1.0
            },
            'num_epochs': 10000,
            'patience': 200
        },
        'Muon': {
            'name': 'muon',
            'learning_rate': 0.005,
            'weight_decay': 0.001,
            'extra_params': {
                'momentum': 0.95,
                'ns_steps': 5
            },
            'num_epochs': 10000,
            'patience': 200
        },
        'SOAP': {
            'name': 'soap',
            'learning_rate': 0.005,
            'weight_decay': 0.001,
            'extra_params': {
                'beta1': 0.9,
                'beta2': 0.999,
                'precond_update_freq': 10
            },
            'num_epochs': 10000,
            'patience': 200
        },
        'Lion': {
            'name': 'lion',
            'learning_rate': 0.0005,
            'weight_decay': 0.05,
            'extra_params': {
                'beta1': 0.9,
                'beta2': 0.99
            },
            'num_epochs': 10000,
            'patience': 200
        }
    }

    # Experiment 1: Basic convergence comparison
    print("\n" + "-" * 80)
    print("EXPERIMENT 1: Convergence Comparison")
    print("-" * 80)

    tracker = ExperimentTracker()

    for opt_name, config in optimizer_configs.items():
        run_single_experiment(
            model_class=model_class,
            model_params=model_params,
            optimizer_config=config,
            data=data,
            experiment_name=opt_name,
            tracker=tracker,
            num_runs=3,
            verbose=True
        )

    # Generate comparison table
    comparison_table = generate_comparison_table(
        tracker, list(optimizer_configs.keys())
    )
    print(comparison_table)

    # Save table
    with open(f'{output_dir}/comparison_table.txt', 'w') as f:
        f.write(comparison_table)

    # Plot convergence
    plot_convergence_comparison(
        tracker,
        list(optimizer_configs.keys()),
        save_path=f'{output_dir}/convergence_comparison.png'
    )

    # Plot memory usage
    plot_memory_comparison(
        tracker,
        list(optimizer_configs.keys()),
        save_path=f'{output_dir}/memory_comparison.png'
    )

    # Experiment 2: Hyperparameter sensitivity for MuP
    print("\n" + "-" * 80)
    print("EXPERIMENT 2: MuP Learning Rate Sensitivity")
    print("-" * 80)

    mup_lr_results = {}
    lr_values = [0.01, 0.02, 0.05, 0.1, 0.2]

    for lr in lr_values:
        print(f"\nTesting learning rate: {lr}")
        config = optimizer_configs['MuP'].copy()
        config['learning_rate'] = lr

        temp_tracker = ExperimentTracker()
        run_single_experiment(
            model_class=model_class,
            model_params=model_params,
            optimizer_config=config,
            data=data,
            experiment_name=f'MuP_lr{lr}',
            tracker=temp_tracker,
            num_runs=1,
            verbose=False
        )

        mup_lr_results[lr] = temp_tracker.summary()[f'MuP_lr{lr}_run0']

    plot_hyperparameter_sensitivity(
        mup_lr_results,
        'Learning Rate',
        save_path=f'{output_dir}/mup_lr_sensitivity.png'
    )

    # Experiment 3: Lion weight decay sensitivity
    print("\n" + "-" * 80)
    print("EXPERIMENT 3: Lion Weight Decay Sensitivity")
    print("-" * 80)

    lion_wd_results = {}
    wd_values = [0.001, 0.01, 0.05, 0.1, 0.2]

    for wd in wd_values:
        print(f"\nTesting weight decay: {wd}")
        config = optimizer_configs['Lion'].copy()
        config['weight_decay'] = wd

        temp_tracker = ExperimentTracker()
        run_single_experiment(
            model_class=model_class,
            model_params=model_params,
            optimizer_config=config,
            data=data,
            experiment_name=f'Lion_wd{wd}',
            tracker=temp_tracker,
            num_runs=1,
            verbose=False
        )

        lion_wd_results[wd] = temp_tracker.summary()[f'Lion_wd{wd}_run0']

    plot_hyperparameter_sensitivity(
        lion_wd_results,
        'Weight Decay',
        save_path=f'{output_dir}/lion_wd_sensitivity.png'
    )

    print("\n" + "=" * 80)
    print("EXPERIMENTS COMPLETE!")
    print(f"Results saved to: {output_dir}/")
    print("=" * 80 + "\n")

    return tracker, mup_lr_results, lion_wd_results


# Example usage with the existing GNN code
if __name__ == "__main__":
    print("Optimizer Experiments Module")
    print("============================")
    print("\nThis module provides comprehensive experimental framework for")
    print("comparing modern optimizers on the Zachary's Karate Club task.")
    print("\nMain function: run_full_experiment_suite()")
    print("\nSee integration_example.py for complete usage example.")