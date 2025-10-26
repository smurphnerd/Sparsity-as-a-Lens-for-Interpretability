# Sparsity as a Lens for Interpretability: Discovering Functional Components in Vision Transformers

This repository contains the code for discovering class-specific sparse subnetworks in Vision Transformers (ViTs), as described in the paper "Sparsity as a Lens for Interpretability: Discovering Functional Components in Vision Transformers."

## Overview

This work investigates the functional organization of Vision Transformers by identifying sparse subnetworks that are specialized for classifying specific ImageNet classes. We develop two approaches:

1. **Gradient-based optimization** - Uses continuous relaxation with straight-through estimators
2. **Evolutionary optimization** - Uses NSGA-II multi-objective genetic algorithm

Our key findings include:
- Early ViT layers contain general-purpose components used across most classes
- Later layers exhibit increasing specialization for specific semantic categories
- 43.1% of class-specific subnetworks achieve improved accuracy while using only ~8% of components
- Specific attention heads show strong affinities for semantic categories (e.g., vehicles, devices)

## Installation

### Requirements

- Python 3.8+
- PyTorch 1.10+
- CUDA-capable GPU (recommended)

### Setup

1. Clone this repository:
```bash
git clone https://github.com/yourusername/sparsity-interp-code.git
cd sparsity-interp-code
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Gradient Descent Method (Recommended)

To discover a class-specific subnetwork using gradient descent:

```bash
python run_gd.py \
    --class_idx 232 \
    --masking_strategy full \
    --w_utility 0.1 \
    --w_sparsity 0.9
```

**Arguments:**
- `--class_idx`: ImageNet class index (0-999)
- `--masking_strategy`: One of `layerwise`, `blockwise`, or `full` (unit-wise)
- `--w_utility`: Weight for classification loss (default: 0.1)
- `--w_sparsity`: Weight for sparsity regularization (default: 0.9)

### Evolutionary Method (NSGA-II)

To discover subnetworks using evolutionary optimization:

```bash
python run_nsga2.py \
    --class_idx 232 \
    --masking_strategy blockwise
```

**Arguments:**
- `--class_idx`: ImageNet class index (0-999)
- `--masking_strategy`: One of `layerwise`, `blockwise`, or `full`

### Masking Strategies

Three granularity levels are available:

| Strategy | Description | Mask Size (ViT-L/16) |
|----------|-------------|---------------------|
| `layerwise` | One mask per transformer layer | 24 |
| `blockwise` | One mask per attention/MLP block | 48 |
| `full` | One mask per attention head or MLP neuron | 98,688 |

**Note:** For `full` (unit-wise) masking, gradient descent significantly outperforms evolutionary methods due to the exponentially larger search space.

## Code Structure

```
.
├── masked_transformer.py    # Core masking implementation with straight-through estimators
├── vit_utils.py            # Dataset loading and preprocessing utilities
├── training.py             # Training functions for both GD and evolutionary methods
├── eval.py                 # Evaluation metrics (accuracy, sparsity)
├── nsga2_problem.py        # NSGA-II problem formulation
├── run_gd.py              # Example script for gradient descent
└── run_nsga2.py           # Example script for evolutionary optimization
```

### Key Components

- **`MaskedTransformer`**: Applies learnable binary masks to ViT components using straight-through estimators
- **`MaskedTransformerEvo`**: Variant for evolutionary optimization with discrete masks
- **`train_single_class_gd()`**: Trains masks using gradient descent with continuous relaxation
- **`train_single_class_evo()`**: Trains masks using NSGA-II multi-objective optimization

## Results

Our experiments on all 1000 ImageNet classes revealed:

- **Hierarchical specialization**: Component usage decreases from 95%+ in early layers to <20% in final layers
- **Pareto improvements**: 43.1% of classes showed improved accuracy with extreme sparsity (>91%)
- **Semantic affinities**: Attention head at layer 24, index 13 has 2.68x affinity for vehicle classes

## Citation

If you use this code in your research, please cite:

```bibtex
@article{murphy2025sparsity,
  title={Sparsity as a Lens for Interpretability: Discovering Functional Components in Vision Transformers},
  author={Murphy, Sean},
  journal={Minor Thesis, Monash University},
  year={2025}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

This work was supervised by Thanh Thi Nguyen at Monash University.
