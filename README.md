# Driver Drowsiness Detection

## Problem Statement
Driver drowsiness is one of the leading causes of fatal traffic accidents worldwide. A momentary lapse in attention due to fatigue can result in catastrophic outcomes. The challenge is to detect subtle physiological indicators of fatigue (e.g., eye closures, yawning) in real-time under volatile cabin environments, and infer an actionable state of driver alertness without relying on intrusive sensors.

## Business Use Cases
1.  **Commercial Fleets / Logistics:** Integration into long-haul truck tracking mechanisms to trigger mandatory rest breaks.
2.  **Ride-sharing Platforms:** Driver health and alertness monitoring for passenger safety (Uber/Lyft safety dashboards).
3.  **Automotive OEMs (In-Cabin Systems):** Embedded within Advanced Driver Assistance Systems (ADAS) and steering wheel alerts.

## Dataset Explanation
The dataset captures facial expressions categorized into 4 raw physiological classes:
- `Open`: Eyes are open and alert.
- `Closed`: Eyes are fully closed.
- `yawn`: Driver is actively yawning.
- `no_yawn`: Neutral mouth state (though often merged conceptually with `Open`).

Through the pipeline, the data is dynamically resized, normalized, and split into 70/15/15 partitions. Robust data augmentations include horizontal flipping, random rotations, contrast variations, and synthetic noise.

## Model Architectures
We deployed two independent solutions:
1.  **Custom Baseline CNN:** A shallow architecture serving as our baseline. It utilizes sequences of `Conv2D` and `MaxPooling2D` followed by dense layers and dropout.
2.  **MobileNetV2 (Transfer Learning):** An industry-grade, lightweight architecture suitable for edge-device deployment. The base is instantiated with ImageNet weights, frozen, and topped with a Custom Classification Head. After initial head convergence, we execute fine-tuning on the last 20 layers for domain-specific adaptability.

## Training Strategy
The training loop utilizes standard robust callbacks:
- `EarlyStopping`: Monitors validation loss to prevent overfitting.
- `ReduceLROnPlateau`: Dynamically decays the learning rate when loss stalls to converge at finer minimums.
- `ModelCheckpoint`: Ensures only the best weights correctly representing the validation set are preserved.

## Results Comparison
| Metric | Custom CNN | MobileNetV2 | Focus Interpretation |
|--------|------------|-------------|----------------------|
| Accuracy | 27.56% | 83.83% | MobileNetV2 achieved significantly higher accuracy, handling nuanced lighting efficiently |
| F1-Score | 0.1618 | 0.8220 | High F1-score confirms robustness across imbalanced classes like yawning vs neutral |
| Speed (FPS)| Very Fast | Fast | MobileNet remains efficient for real-time edge processing despite deeper architecture |

*Final evaluation metrics indicate MobileNetV2 easily outperformed the baseline Custom CNN.*

## Decision Fusion Logic
Raw single-frame predictions act erratically due to glitches (e.g., blinking is not sleeping). We utilize a **Sliding Window Average (N=60 frames)** to decode raw inference into 3 robust stages:
*   **Alert [0.0 - 0.5]:** Dominated by `Open` and `no_yawn`.
*   **Mild [0.5 - 1.5]:** Transitions due to frequent `yawn` occurrences.
*   **Severe [1.5+]:** Heavy saturation of `Closed` and `yawn` frames.

## Fatigue Progression Interpretation
Using our simulation module (`src/progression.py`), we track how driver fatigue deteriorates over a 30-minute window. The curve elegantly maps minute-by-minute averages, filtering out isolated blinks while accurately capturing the onset of microsleep patterns. This time-series logic is crucial for early-warning ADAS triggers.

## Limitations & Future Scope
- **Current Limitations:** Reduced performance against heavy occlusions (like dark sunglasses or N95 masks) and absolute zero-light scenarios lacking IR.
- **Future Scope:** Integrating an object detection branch (YOLO) exclusively bounding the eyes, and expanding the dataset utilizing explicit NIR (Near Infrared) video feeds for night-time resilience.
