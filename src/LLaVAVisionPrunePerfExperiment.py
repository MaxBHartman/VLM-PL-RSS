"""
In this experiment, we check to see that pruning less-useful vision tokens improves speed of model 
with minimal performance degradation. 

The experiment is setup as follows:
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from LLaVAVisionPrune import VisionPruner
import pandas as pd
import time
import matplotlib.pyplot as plt
import numpy as np
import json

TF_INSTRUCTION = "Respond with exactly 'yes' or 'no'."

class LLaVAVisionPrunePerfExperiment:
    def __init__(self, qna_csv_path, image_dir):
        self.visionPruner = VisionPruner()
        
        print("Loading dataset...")
        qna_full = pd.read_csv(qna_csv_path)
        
        # Filter to only True/False questions
        self.qna = qna_full[qna_full['answer_type'] == 'TF'].reset_index(drop=True)
        self.image_dir = image_dir
        
        # Add image_path column for easy access
        self.qna['image_path'] = self.qna['img_id'].apply(
            lambda img_id: os.path.join(image_dir, f"{img_id}.tif")
        )
        print(f"Loaded {len(self.qna)} question-answer pairs")
        print(f"Answer type distribution:\n{self.qna['answer_type'].value_counts()}")

    def run_single_speed_test(self, topKPercent, num_samples=None):
        """Run speed test on num_samples from the dataset."""
        num_correct = 0
        total_time = 0
        results = {}
        for idx, row in self.qna.iterrows():
            if num_samples is not None and idx == num_samples:
                break
            
            image_path = row['image_path']
            question = row['question'] + TF_INSTRUCTION
            answer = row['answer']
            start_time = time.perf_counter()
            response = self.visionPruner.forward(image_path, topKPercent=topKPercent, prompt=question).replace(".", "")
            results[question] = response
            end_time = time.perf_counter()
            total_time += (end_time - start_time)
            if answer.lower() == response.lower():
                num_correct+=1
        return total_time / num_samples, num_correct / num_samples, results
    
    def run_experiment(self, topKPercents, num_samples):
        accuracies = []
        times = []
        results = {}
        for topKPercent in topKPercents:
            average_time, accuracy, curResults = self.run_single_speed_test(topKPercent, num_samples)
            print("Completed test with topKPercent=", topKPercent)
            times.append(average_time)
            accuracies.append(accuracy)
            results[topKPercent] = curResults
        
        with open("result_data.json", "w") as json_file:
            json.dump(results, json_file, indent=4)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        ax1.plot(topKPercents, times)
        ax1.set_title("Time vs topKPercent")
        ax1.set_xlabel("topKPercent")
        ax1.set_ylabel("Average Time (s)")
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(topKPercents, accuracies)
        ax2.set_title("Accuracy vs topKPercent")
        ax2.set_xlabel("topKPercent")
        ax2.set_ylabel("Accuracy")
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig("vision_prune_experiment.png", dpi=150, bbox_inches='tight')

if __name__ == "__main__":
    experiment = LLaVAVisionPrunePerfExperiment(
        qna_csv_path="data/RSVQA/qna.csv",
        image_dir="data/RSVQA/Images_LR"
    )
    topKPercents =[0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
    experiment.run_experiment(topKPercents, 1000)
