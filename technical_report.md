# Technical Report: Spacetimeformer Implementation Details

## 1. Purpose
The **Spacetimeformer** is a Transformer-based architecture designed for long-range multivariate spatiotemporal forecasting. Unlike traditional time series models that treat variables as a single vector per timestep (temporal attention) or Graph Neural Networks that use explicit spatial graphs, the Spacetimeformer flattens the multivariate sequence so that each token represents a single variable at a single timestep. This allows the model to learn complex spatiotemporal patterns directly through attention mechanisms.

## 2. Python Implementation Architecture
The repository is structured as a Python package named `spacetimeformer`. The implementation leverages **PyTorch Lightning** for training orchestration.

### Key Components:
- **`spacetimeformer_model.py`**: Contains the `Spacetimeformer_Forecaster` class, which inherits from `stf.Forecaster` (a `pl.LightningModule`). It manages the high-level training logic, loss computation, and optimization.
- **`nn/model.py`**: Implements the core `Spacetimeformer` `nn.Module`.
- **`nn/encoder.py` & `nn/decoder.py`**: Define the Transformer encoder and decoder layers, which support both global and local attention.
- **`nn/embed.py`**: Handles the spatiotemporal and temporal embedding logic.
- **`nn/attn.py`**: Contains various attention implementations (Full, ProbSparse, Performer).
- **`data/`**: Manages data loading and preprocessing through `DataModule` and `CSVTorchDset`.

## 3. Data Preparation & Structures
The model expects multivariate sequence-to-sequence data in the format:
- `x_context`, `y_context`: Historical covariates and values.
- `x_target`, `y_target`: Future covariates and values (to be predicted).

### Data Transformation Pipeline:
1.  **Time Feature Extraction**: Datetime columns are converted into periodic features (Year, Month, Day, Weekday, Hour, Minute) normalized between -1 and 1.
2.  **Scaling**: Target and exogenous variables are typically standardized using `StandardScaler`.
3.  **Slicing**: The `CSVTorchDset` creates sliding window samples of size `context_points + target_points`.
- **Spatiotemporal Flattening**: In "spatio-temporal" mode, the input of shape $(Batch, Length, Variables)$ is transformed. The implementation uses a **Variable-major** flattening: all time steps for the first variable are followed by all time steps for the second variable, and so on.
    - Input: $(B, L, N)$ where $N$ is the number of variables.
    - Flattened: $(B, N \times L, 1)$.
    - Sequence Order: $(V_1, T_1), (V_1, T_2), \dots, (V_1, T_L), (V_2, T_1), \dots, (V_N, T_L)$.

## 4. Spacetimeformer Model Architecture

![](readme_media/spacetimeformer_arch.png)

### Embedding Layer
The spatiotemporal embedding for a value $y_{t,v}$ at time $t$ for variable $v$ is a summation of several embeddings:
$$E_{t,v} = E_{val\_time}(y_{t,v}, \text{Time2Vec}(x_t)) + E_{space}(v) + E_{pos}(t, v) + E_{given}(g_{t,v})$$

- **$E_{val\_time}$**: A linear projection of the concatenated variable value and its time features. Time features $x_t$ are first processed by a **Time2Vec** layer, which produces one linear feature and several periodic features (sine activations):
  $$\text{Time2Vec}(\tau)[i] = \begin{cases} \omega_i \tau + \phi_i & \text{if } i = 0 \\ \sin(\omega_i \tau + \phi_i) & \text{if } i > 0 \end{cases}$$
- **$E_{space}$**: A learnable embedding unique to each variable index $v$.
- **$E_{pos}$**: A position embedding (either absolute learnable or Time2Vec-based).
- **$E_{given}$**: A binary embedding indicating whether the value was provided as input or is a placeholder to be predicted (or was dropped during reconstruction dropout).

### Encoder and Decoder Layers
The architecture follows a pre-norm Transformer design. Each layer consists of:

1.  **Local Attention**: Attention is restricted to tokens belonging to the same variable across time. This is achieved by reshaping the sequence to fold the variable dimension into the batch dimension before applying attention.
2.  **Global Attention**: Attention across all variables and all timesteps. To handle the $(L \times N)^2$ complexity, efficient mechanisms are employed.
    - **Windowing**: The `WindowTime` operation can split the time dimension into multiple windows, reducing the attention complexity to $\mathcal{O}((N \times L/W)^2)$ per window, where $W$ is the number of windows.
3.  **Feed-Forward Network**: Standard position-wise MLP, implemented as 1x1 convolutions.
4.  **Normalization**: Supports `LayerNorm`, `BatchNorm`, `ScaleNorm`, or `PowerNorm`.

### Decoder-Specifics
The decoder uses both self-attention (on the target sequence) and cross-attention (between target and encoder output).
- **Start Token**: Similar to the Informer, the decoder input can be prepended with a "start token" consisting of the last `start_token_len` points of the context sequence to provide immediate historical context.

### Attention Mechanisms
- **Full Attention**: Standard $\mathcal{O}(N^2)$ attention.
- **Performer**: Linear $\mathcal{O}(N)$ attention using Favor+ random features.
- **ProbSparse**: $\mathcal{O}(L \log L)$ attention from the Informer architecture.

## 5. Training Loop
The training is managed by PyTorch Lightning and the `Spacetimeformer_Forecaster` class.

### Multi-Objective Loss:
The total loss is a weighted sum:
$$\mathcal{L}_{total} = \mathcal{L}_{forecast} + \lambda_{class} \mathcal{L}_{class} + \lambda_{recon} \mathcal{L}_{recon}$$

- **Forecasting Loss ($\mathcal{L}_{forecast}$)**: MSE or MAE between predicted and actual target values ($y_target$).
- **Classification Loss ($\mathcal{L}_{class}$)**: An auxiliary task where the model predicts the variable index of a token, helping the encoder retain spatial identity.
- **Reconstruction Loss ($\mathcal{L}_{recon}$)**: Computed when "Reconstruction Dropout" is active, forcing the encoder to predict masked context values.

### Optimization:
- **Optimizer**: AdamW.
- **Scheduler**: A custom `WarmupReduceLROnPlateau` scheduler that linearly increases the learning rate during a warmup phase and then reduces it when the validation loss plateaus.

## 6. System Requirements

### Software:
- **Python**: 3.8
- **PyTorch**: 1.11.0
- **PyTorch Lightning**: 1.6
- **Torchmetrics**: 0.5.1
- **Key Libraries**: `performer-pytorch`, `nystrom-attention`, `einops`, `pandas`, `scikit-learn`.

### Hardware:
- **GPU**: Highly recommended. Spatiotemporal attention results in very long sequences ($Length \times Variables$).
- **VRAM**: For large datasets (e.g., traffic with 800+ variables), significant VRAM (up to 80GB A100) may be required depending on the chosen attention mechanism and window settings. Smaller models can run on 8-16GB GPUs.
- **Memory**: Sufficient RAM for handling large CSV datasets in memory during the preprocessing stage.
