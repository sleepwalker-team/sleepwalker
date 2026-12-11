"""Online robust scaling preprocessor based on running quantile estimates."""

from collections.abc import Sequence
from typing import Any

import torch
from jaxtyping import Float

from sleepwalker.models.preprocessors.Preprocessor import Preprocessor


class RobustScaler(Preprocessor):
    """Scale features by running median and interquartile range.

    Args:
        lower_quantile: Lower quantile used for the IQR estimate.
        upper_quantile: Upper quantile used for the IQR estimate.
    """

    def __init__(self, lower_quantile: float = 0.25, upper_quantile: float = 0.75, channels: Sequence[int] | None = None, **kwargs: Any) -> None:
        super().__init__(channels=channels)

        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

        self.is_initialized = False
        self.num_features = None
        self.cnt = 0

        self.register_buffer("n", torch.zeros(0))                       # (F,)
        self.register_buffer("marker_heights", torch.zeros(0, 5))       # (F,5)
        self.register_buffer("marker_positions", torch.zeros(0, 5))     # (F,5)
        self.register_buffer("desired_positions", torch.zeros(0, 5))    # (F,5)
        self.register_buffer("initialized", torch.zeros(0, dtype=torch.bool))  # (F,)

    def requires_warmup(self) -> bool:
        """Return whether this preprocessor requires warmup."""
        return True

    def push(self, new_data: torch.Tensor) -> None:
        """Update running quantile estimates from one batch."""
        # Flatten the first two dimensions (batch_size * num_samples, num_features)

        batch_size, num_samples, num_features = new_data.shape
        device = new_data.device

        if not self.is_initialized:
            self.num_features = num_features
            self.n = torch.zeros(num_features)  # To track counts for each feature

            # Initialize tensors to store 5 markers (for the P² algorithm) for each feature
            self.marker_heights = torch.zeros(num_features, 5,device=device)
            self.marker_positions = torch.arange(5).expand(num_features, 5).float().to(device)
            self.desired_positions = torch.zeros(num_features, 5,device=device)

            self.initialized = torch.zeros(num_features, dtype=torch.bool,device=device)
            self.is_initialized = True
            self.cnt = 0

        new_data_flat = new_data.view(-1, num_features)  # Shape: (batch_size * num_samples, num_features)

        for feature in range(self.num_features):  # pyright: ignore[reportArgumentType]
            feature_data = new_data_flat[:, feature]
            if not self.initialized[feature]:
                # Initialize marker heights with the sorted feature data
                sorted_data = torch.sort(feature_data)[0]
                num_samples_flat = sorted_data.size(0)
                self.marker_heights[feature] = sorted_data[torch.tensor([
                    0,
                    int(num_samples_flat * self.lower_quantile),
                    num_samples_flat // 2,
                    int(num_samples_flat * self.upper_quantile),
                    -1
                ])]
                self.initialized[feature] = True

            else:
                # Incrementally update the marker positions and heights using the P² algorithm
                self.update_markers(feature, feature_data)

    def update_markers(self, feature: int, feature_data: torch.Tensor) -> None:
        """
        Vectorized incremental update of the 5 markers using the P² algorithm for the specified feature,
        ensuring that marker heights are adjusted based on data influence.
        """
        # Sort feature_data to handle all values at once
        sorted_data, _ = torch.sort(feature_data)

        # Determine insertion points (k) for each value in sorted_data
        k_values = torch.sum(sorted_data.view(-1, 1) >= self.marker_heights[feature], dim=1).clamp(0, 4)

        # Update markers in a vectorized manner for all values in the batch
        self.marker_heights[feature, 0] = torch.min(self.marker_heights[feature, 0], sorted_data[0])
        self.marker_heights[feature, 4] = torch.max(self.marker_heights[feature, 4], sorted_data[-1])

        for i in range(1, 4):
            # Adjust internal marker positions based on the batch influence
            mask = (k_values == i)
            if mask.any():
                # Vectorized adjustment for marker positions
                self.adjust_marker_positions(feature, i, sorted_data[mask])

    def adjust_marker_positions(self, feature: int, k: int,  values: torch.Tensor) -> None:
        """
        Adjust marker heights in a vectorized manner based on the batch influence.
        """
        delta_pos = (self.marker_positions[feature, k + 1] - self.marker_positions[feature, k - 1])
        if delta_pos == 0:
            return  # Avoid division by zero

        # Perform parabolic adjustment of marker heights for the batch
        parabolic_adjustment = (values - self.marker_heights[feature, k]) * \
                            (self.marker_heights[feature, k + 1] - self.marker_heights[feature, k - 1]) / delta_pos
        self.marker_heights[feature, k] += parabolic_adjustment.mean()  # Use mean adjustment for the batch
        self.marker_positions[feature, k] += values.size(0)  # Shift marker position by the batch size

    def update_selected(self, data: torch.Tensor) -> None:
        """Alias `push` and increment the update counter."""
        self.push(data)
        self.cnt += 1

    def transform_selected(self, data: Float[torch.Tensor, " *shape"]) -> Float[torch.Tensor, " *shape"]:
        """Scale data using the current median and IQR estimates."""
        if self.is_initialized: #and self.cnt > 100
            batch_size, num_samples, num_features = data.shape

            # Flatten the first two dimensions for scaling
            data_flat = data.view(-1, num_features)  # Shape: (batch_size * num_samples, num_features)

            # Compute IQR for each feature
            iqr = self.marker_heights[:, 3] - self.marker_heights[:, 1]
            iqr[iqr == 0] = 1  # To avoid division by zero, treat zero IQR as 1

            # Center by the median (marker 2) and scale by IQR
            scaled_data_flat = (data_flat - self.marker_heights[:, 2]) / iqr

            # Reshape scaled data back to the original shape (batch_size, num_samples, num_features)
            return scaled_data_flat.view(batch_size, num_samples, num_features)

        return data

