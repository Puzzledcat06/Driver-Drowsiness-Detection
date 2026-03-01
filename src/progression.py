import numpy as np
import matplotlib.pyplot as plt
import os
import yaml
from fusion import FatigueFusion

def load_config(config_path="configs/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def simulate_driving_session(frames=1800):
    """
    Phase 6: Fatigue Progression Curve
    Simulate a 30-minute session at 1 fps (1800 frames).
    Constructs a plausible deteriorating driving session.
    """
    session = []
    
    # Min 0-10: Mostly Alert
    session.extend(np.random.choice(["Open", "no_yawn", "yawn"], size=600, p=[0.7, 0.2, 0.1]))
    
    # Min 10-20: Mild Fatigue
    session.extend(np.random.choice(["Open", "no_yawn", "yawn", "Closed"], size=600, p=[0.4, 0.2, 0.3, 0.1]))
    
    # Min 20-30: Severe Fatigue
    session.extend(np.random.choice(["yawn", "Closed", "Open"], size=600, p=[0.3, 0.6, 0.1]))
    
    return session

def generate_progression_curve(session_frames):
    config = load_config()
    window_size = config.get('fusion', {}).get('window_size', 60)
    fusion = FatigueFusion(window_size=window_size)
    
    minute_averages = []
    current_minute_scores = []
    
    for i, frame_class in enumerate(session_frames):
        fusion.add_prediction(frame_class)
        # We record the smoothed score for the frame
        smoothed_score = fusion.get_smoothed_fatigue()
        current_minute_scores.append(smoothed_score)
        
        # Every 60 frames = 1 minute, compute mean per minute
        if (i + 1) % 60 == 0:
            minute_averages.append(np.mean(current_minute_scores))
            current_minute_scores = []
            
    # Plotting Phase 6.4
    minutes = np.arange(1, len(minute_averages) + 1)
    
    plt.figure(figsize=(12, 5))
    plt.plot(minutes, minute_averages, marker='o', linestyle='-', color='indigo', linewidth=2)
    plt.axhline(y=0.5, color='orange', linestyle='--', label='Alert -> Mild Threshold')
    plt.axhline(y=1.5, color='red', linestyle='--', label='Mild -> Severe Threshold')
    
    # Annotate transitions
    mild_idx = next((i for i, v in enumerate(minute_averages) if v >= 0.5), None)
    if mild_idx:
        plt.annotate('Mild Transition', xy=(minutes[mild_idx], minute_averages[mild_idx]), 
                     xytext=(minutes[mild_idx]-2, minute_averages[mild_idx]+0.3),
                     arrowprops=dict(facecolor='black', arrowstyle='->'))
                     
    severe_idx = next((i for i, v in enumerate(minute_averages) if v >= 1.5), None)
    if severe_idx:
        plt.annotate('Severe Transition', xy=(minutes[severe_idx], minute_averages[severe_idx]), 
                     xytext=(minutes[severe_idx]-2, minute_averages[severe_idx]+0.3),
                     arrowprops=dict(facecolor='black', arrowstyle='->'))

    plt.fill_between(minutes, 0, 0.5, color='green', alpha=0.1)
    plt.fill_between(minutes, 0.5, 1.5, color='orange', alpha=0.1)
    plt.fill_between(minutes, 1.5, 2.0, color='red', alpha=0.1)

    plt.yticks([0, 1, 2], ['Alert (0)', 'Mild (1)', 'Severe (2)'])
    plt.xlabel('Time (Minutes)')
    plt.ylabel('Fatigue Level')
    plt.title('Driver Fatigue Progression Curve')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    
    os.makedirs('reports', exist_ok=True)
    out_path = 'reports/fatigue_curve.png'
    plt.savefig(out_path)
    print(f"Fatigue curve saved to {out_path}")
    plt.close()

if __name__ == "__main__":
    print("Simulating 30-minute driving session...")
    frames = simulate_driving_session(1800)
    generate_progression_curve(frames)
