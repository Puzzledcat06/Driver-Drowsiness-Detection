# Phase 7: Robustness Analysis

This document details the expected performance and failure modes of the Driver Drowsiness Detection models under edge-case scenarios frequently encountered in real-world driving environments.

## Tested Conditions & Expected Behavior

### 1. Low Light / Night Driving
*   **Behavior:** Camera sensors introduce noise at high ISO settings, reducing edge definition around the eyes and mouth.
*   **Failure Case:** Misclassification of `Open` eyes as `Closed` due to heavy shadowing across the eye socket, triggering false "Severe" fatigue stages.
*   **Reason:** Models were primarily trained on well-lit (daytime) data. Global average pooling loses spatial contrast details in dark features.
*   **Improvement:** Augmentation with random brightness reduction and contrast stretching is currently implemented (`data_loader.py`), but explicit IR (Infrared) datasets should be added for production readiness.

### 2. Face Partially Covered (e.g., Masks, Scarves)
*   **Behavior:** The mouth region is occluded, entirely removing the `yawn` feature.
*   **Failure Case:** The model predicts strictly `Open` or `Closed`, skipping the `Mild` transition phase.
*   **Reason:** The CNN attempts to find features where they do not exist, leading to confident but incorrect fallback classes, or fluctuating noisy predictions.
*   **Improvement:** Implement an explicit "Occluded" class or integrate an object-detection pre-stage that isolates the eye region directly when the mouth is missing.

### 3. Glasses / Sunglasses
*   **Behavior:** Reflections off glasses, thick rims, or tinted lenses obscure the pupils.
*   **Failure Case:** Sunglasses cause continuous `Closed` predictions, assuming dark regions denote closed eyelids. Reflective glare masks the iris, sometimes registering as `Closed`.
*   **Reason:** The model overfits to the visible iris and sclera (white space of the eye) for its `Open` features.
*   **Improvement:** Inject glare augmentation (using synthetic flares) and explicitly add cases of people wearing reflective frames into the training split.

### 4. Side Angle / Head Pose
*   **Behavior:** User checks mirrors, leading to profile or semi-profile angles.
*   **Failure Case:** The asymmetry confuses the flattened spatial maps, often registering as `Closed` or dropping face detection entirely if cascading cascades are used.
*   **Reason:** Softmax forces a prediction, and asymmetrical eyelid visibility mimics the partial shapes of closed eyes.
*   **Improvement:** Train on multipose datasets (like YawDD) and apply arbitrary rotation combinations. Sliding window fusion (implemented in `fusion.py`) actively mitigates short-term profile glances by averaging over 60 frames.

## Sliding Window Mitigation
Short-term robustness issues (like a user briefly looking away, or passing through a tunnel) are significantly smoothed out by our **Decision Fusion Logic**. A false misclassification for 5-10 frames will barely shift the smoothed fatigue score out of the "Alert" zone, preventing dangerous false alarms in the vehicle cabin.
