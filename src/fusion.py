from collections import deque
import numpy as np
import yaml

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

class FatigueFusion:
    def __init__(self, window_size=60):
        """
        Phase 5: Decision Fusion Logic
        Implements a sliding window average over the last `window_size` frames.
        """
        self.window_size = window_size
        self.history = deque(maxlen=window_size)
        
        # Mapping 4 classes -> 3 stages
        # "Open", "no_yawn" -> 0 (Alert)
        # "yawn" -> 1 (Mild)
        # "Closed" -> 2 (Severe)
        self.class_to_fatigue = {
            "Open": 0,
            "no_yawn": 0,
            "yawn": 1,
            "Closed": 2
        }
        
    def add_prediction(self, class_name):
        """
        Maps a 4-class raw prediction string into a fatigue int and appends to sliding window.
        """
        raw_score = self.class_to_fatigue.get(class_name, 0)
        self.history.append(raw_score)
        
    def get_smoothed_fatigue(self):
        """
        Returns the sliding window average of the fatigue score.
        """
        if not self.history:
            return 0.0
        return np.mean(self.history)
        
    def get_fatigue_stage(self):
        """
        Categorizes smoothed output into 3 distinct stages.
        """
        score = self.get_smoothed_fatigue()
        if score < 0.5:
            return "Alert"
        elif score < 1.5:
            return "Mild"
        else:
            return "Severe"

if __name__ == "__main__":
    fusion = FatigueFusion(window_size=10)
    # Simulate adding some predictions
    for state in ["Open", "Open", "yawn", "Closed", "Closed"]:
        fusion.add_prediction(state)
        print(f"Added {state}. Smoothed Score: {fusion.get_smoothed_fatigue():.2f} -> {fusion.get_fatigue_stage()}")
