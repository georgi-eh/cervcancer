"""
Demo script showing how to use the Cervical Cancer Diagnosis Agent
"""

import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from diagnosis_agent import DiagnosisAgent


def demo_single_image():
    """Demonstrate analyzing a single image"""
    print("=" * 70)
    print("DEMO: Single Image Analysis")
    print("=" * 70)
    
    # Initialize the agent
    print("\n1. Initializing Diagnosis Agent...")
    agent = DiagnosisAgent()
    
    # Analyze an image (replace with your image path)
    image_path = "path/to/your/image.png"
    
    # For demo purposes, we'll show what would happen
    print(f"\n2. Analyzing image: {image_path}")
    print("   (Replace 'path/to/your/image.png' with an actual image path)")
    
    # This is how you would analyze an image:
    # result = agent.analyze(image_path)
    
    # Display results
    # print("\n3. Results:")
    # print(result)
    
    # Save annotated image
    # result.save_annotated_image("output_annotated.png")
    
    print("\n" + "=" * 70)


def demo_batch_analysis():
    """Demonstrate analyzing multiple images"""
    print("=" * 70)
    print("DEMO: Batch Image Analysis")
    print("=" * 70)
    
    # Initialize the agent
    print("\n1. Initializing Diagnosis Agent...")
    agent = DiagnosisAgent()
    
    # List of images to analyze
    image_paths = [
        "path/to/image1.png",
        "path/to/image2.jpg",
        "path/to/image3.tiff"
    ]
    
    print(f"\n2. Analyzing {len(image_paths)} images...")
    print("   (Replace with actual image paths)")
    
    # This is how you would batch analyze:
    # results = agent.batch_analyze(image_paths, output_dir="output_results")
    
    # Process results
    # for i, result in enumerate(results):
    #     if result is not None:
    #         print(f"\nImage {i+1}:")
    #         print(f"  Risk Score: {result.risk_score}/100")
    #         print(f"  Category: {result.risk_category}")
    
    print("\n" + "=" * 70)


def demo_with_mock_image():
    """Demonstrate with a mock image (for testing without real data)"""
    import numpy as np
    from PIL import Image
    
    print("=" * 70)
    print("DEMO: Analysis with Mock Image")
    print("=" * 70)
    
    # Create a mock image for testing
    print("\n1. Creating mock test image...")
    mock_image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    mock_path = "/tmp/mock_cervical_image.png"
    Image.fromarray(mock_image).save(mock_path)
    print(f"   Mock image saved to: {mock_path}")
    
    # Initialize the agent
    print("\n2. Initializing Diagnosis Agent...")
    try:
        agent = DiagnosisAgent()
        
        # Analyze the mock image
        print("\n3. Analyzing mock image...")
        result = agent.analyze(mock_path)
        
        # Display results
        print("\n4. Results:")
        print(result)
        
        # Save annotated image
        output_path = "/tmp/mock_annotated.png"
        result.save_annotated_image(output_path)
        print(f"\n5. Annotated image saved to: {output_path}")
        
        # Display detailed information
        print("\n6. Detailed Information:")
        print(f"   Risk Score: {result.risk_score:.2f}/100")
        print(f"   Risk Category: {result.risk_category}")
        print(f"   Recommendation: {result.recommendation}")
        if result.probabilities is not None:
            print(f"\n   Class Probabilities:")
            print(f"     Normal: {result.probabilities[0]:.4f}")
            print(f"     LSIL: {result.probabilities[1]:.4f}")
            print(f"     HSIL: {result.probabilities[2]:.4f}")
            print(f"     Cancer: {result.probabilities[3]:.4f}")
        
    except Exception as e:
        print(f"\nNote: Analysis requires trained model weights.")
        print(f"Error: {e}")
        print("\nTo use the agent with real images:")
        print("1. Train models using: python training/train.py --dataset dccl --data_path /path/to/data")
        print("2. Or download pre-trained weights to: diagnosis_agent/models/weights/")
    
    print("\n" + "=" * 70)


def main():
    """Run all demos"""
    print("\n" + "=" * 70)
    print(" CERVICAL CANCER DIAGNOSIS AGENT - DEMO")
    print("=" * 70)
    
    # Show basic usage example
    print("\n" + "=" * 70)
    print("BASIC USAGE")
    print("=" * 70)
    print("""
from diagnosis_agent import DiagnosisAgent

# Initialize the agent
agent = DiagnosisAgent()

# Analyze a single image
result = agent.analyze("patient_image.png")

# View results
print(result.risk_score)        # e.g., 73
print(result.risk_category)     # e.g., "High Risk"
print(result.recommendation)    # e.g., "Biopsy recommended"

# Save annotated image with risk regions highlighted
result.save_annotated_image("result_with_overlay.png")
""")
    
    # Run demos
    print("\n" + "=" * 70)
    print("RUNNING DEMOS")
    print("=" * 70)
    
    demo_single_image()
    print("\n")
    demo_batch_analysis()
    print("\n")
    demo_with_mock_image()
    
    print("\n" + "=" * 70)
    print("DEMO COMPLETE")
    print("=" * 70)
    print("\nFor more information, see README.md")
    print("")


if __name__ == "__main__":
    main()
