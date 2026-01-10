"""
Example usage of the Diagnosis Agent.

This script demonstrates how to use the DiagnosisAgent for cervical cancer diagnosis.
"""
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from diagnosis_agent import DiagnosisAgent


def example_basic_usage():
    """Basic usage example."""
    print("=" * 80)
    print("EXAMPLE 1: Basic Usage")
    print("=" * 80)
    
    # Initialize the agent
    # Note: Weights files are optional - models can run with random initialization
    # In production, you would provide trained model weights
    agent = DiagnosisAgent(
        segmentation_weights=None,  # Path to U-Net weights (e.g., "weights/unet_cervical.pth")
        classifier_weights=None,     # Path to classifier weights (e.g., "weights/resnet50_bethesda.pth")
        model_name='resnet50'        # Use ResNet-50 architecture
    )
    
    print("\n✓ Agent initialized successfully")
    print(f"✓ Using classification model: resnet50")
    print(f"✓ Bethesda classes: {agent.class_names}")


def example_image_analysis():
    """Example of analyzing a single image."""
    print("\n" + "=" * 80)
    print("EXAMPLE 2: Image Analysis")
    print("=" * 80)
    
    # Initialize agent
    agent = DiagnosisAgent()
    
    # In a real scenario, you would provide an actual image path
    image_path = "patient_sample.png"
    
    print(f"\nTo analyze an image:")
    print(f"  result = agent.analyze_image('{image_path}')")
    print(f"\nAccess results:")
    print(f"  print(result.classification)  # e.g., 'HSIL'")
    print(f"  print(result.confidence)      # e.g., 0.875")
    print(f"  print(result.biopsy_recommended)  # e.g., True")


def example_complete_workflow():
    """Complete workflow example."""
    print("\n" + "=" * 80)
    print("EXAMPLE 3: Complete Workflow")
    print("=" * 80)
    
    print("\nComplete diagnosis workflow:")
    print("""
# 1. Initialize agent with trained weights
agent = DiagnosisAgent(
    segmentation_weights="weights/unet_cervical.pth",
    classifier_weights="weights/resnet50_bethesda.pth"
)

# 2. Analyze patient sample
result = agent.analyze_image("patient_pap_smear.png")

# 3. Review results
print(f"Classification: {result.classification}")
print(f"Confidence: {result.confidence:.2%}")
print(f"Biopsy Recommended: {result.biopsy_recommended}")

# 4. Generate visualization
agent.visualize_results(result, save_path="patient_results.png")

# 5. Generate PDF report
patient_info = {'Patient ID': 'P12345', 'Name': 'Jane Doe'}
agent.save_report(result, "diagnosis_report.pdf", patient_info=patient_info)
    """)


def main():
    """Run all examples."""
    print("\n")
    print("╔" + "═" * 78 + "╗")
    print("║" + " " * 20 + "DIAGNOSIS AGENT EXAMPLES" + " " * 34 + "║")
    print("╚" + "═" * 78 + "╝")
    
    try:
        example_basic_usage()
        example_image_analysis()
        example_complete_workflow()
        
        print("\n" + "=" * 80)
        print("IMPORTANT NOTES")
        print("=" * 80)
        print("""
1. Model Weights: For actual diagnosis, provide trained model weights
2. Bethesda System: 8 classification categories (NILM, ASC-US, LSIL, etc.)
3. Medical Disclaimer: This is a decision support tool, not a diagnostic device
4. All results must be reviewed by qualified medical professionals
        """)
        
        print("\n✓ All examples completed successfully!")
        
    except Exception as e:
        print(f"\n✗ Error running examples: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
