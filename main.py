import sys
import os

# Add src to the python path to allow importing its modules
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import train
import evaluate
import progression
import subprocess
import time

def main():
    print("=" * 60)
    print("DRIVER DROWSINESS DETECTION CAPSTONE PIPELINE")
    print("=" * 60)
    
    print("\\n[PHASE 1] Data Preparation & EDA")
    print("Assuming data is already structured in /data. If not, refer to setup_eda.py.")
    time.sleep(1)
    
    print("\\n[PHASE 2 & 3] Model Development and Training")
    print("This phase builds the Custom CNN and MobileNetV2 models.")
    # The block inside train.py will execute its logic. We just need to trigger the main block.
    # We can use subprocess to call the scripts directly to ensure clean environmental state,
    # or just call functions. Using subprocess is safer for memory clearing between TF runs.
    
    try:
        # Run Training
        subprocess.run(["venv\\Scripts\\python.exe", "src\\train.py"], check=True)
        
        # Run Evaluation
        print("\\n[PHASE 4] Model Evaluation and Confusion Matrices")
        subprocess.run(["venv\\Scripts\\python.exe", "src\\evaluate.py"], check=True)
        
        # Run Progression Simulation
        print("\\n[PHASE 5 & 6] Decision Fusion & Fatigue Progression Simulation")
        subprocess.run(["venv\\Scripts\\python.exe", "src\\progression.py"], check=True)
        
        # Summarize
        print("\\n" + "=" * 60)
        print("Pipeline Execution Complete!")
        print("=" * 60)
        print("All models have been trained, evaluated, and saved.")
        print("Confusion Matrices are located in: `reports/confusion_matrices/`")
        print("Fatigue Progression curve is saved as: `reports/fatigue_curve.png`")
        print("\\nTo launch the interactive UI, run your Streamlit app:")
        print("  streamlit run app.py")
        print("=" * 60)
        
    except subprocess.CalledProcessError as e:
        print(f"\\nPipeline failed during execution. Error: {e}")

if __name__ == "__main__":
    main()
