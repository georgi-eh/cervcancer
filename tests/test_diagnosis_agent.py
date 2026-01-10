"""
Comprehensive test script for the Diagnosis Agent.
Tests core functionality without requiring actual image files.
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import tempfile
import os

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from diagnosis_agent import DiagnosisAgent, BETHESDA_CLASSES


def create_dummy_image(size=(224, 224)):
    """Create a dummy RGB image for testing."""
    return Image.fromarray(np.random.randint(0, 255, (*size, 3), dtype=np.uint8))


def test_imports():
    """Test that all modules can be imported."""
    print("\n" + "="*80)
    print("TEST 1: Module Imports")
    print("="*80)
    
    try:
        from diagnosis_agent import DiagnosisAgent, DiagnosisResult, BETHESDA_CLASSES
        from diagnosis_agent.models import UNet, ResNetClassifier, create_classifier
        from diagnosis_agent.data import preprocess_for_model, get_training_transforms
        from diagnosis_agent.inference import create_inference_pipeline
        from diagnosis_agent.reports import generate_report
        print("✓ All imports successful")
        return True
    except Exception as e:
        print(f"✗ Import failed: {e}")
        return False


def test_config():
    """Test configuration."""
    print("\n" + "="*80)
    print("TEST 2: Configuration")
    print("="*80)
    
    try:
        assert len(BETHESDA_CLASSES) == 8, "Should have 8 Bethesda classes"
        assert "NILM" in BETHESDA_CLASSES, "Should include NILM"
        assert "HSIL" in BETHESDA_CLASSES, "Should include HSIL"
        print(f"✓ Configuration valid")
        print(f"✓ Bethesda classes: {BETHESDA_CLASSES}")
        return True
    except Exception as e:
        print(f"✗ Configuration test failed: {e}")
        return False


def test_agent_initialization():
    """Test agent initialization."""
    print("\n" + "="*80)
    print("TEST 3: Agent Initialization")
    print("="*80)
    
    try:
        agent = DiagnosisAgent(
            segmentation_weights=None,
            classifier_weights=None,
            model_name='resnet50'
        )
        print("✓ Agent initialized successfully")
        print(f"✓ Device: {agent.device}")
        print(f"✓ Model: {agent.model_name}")
        return True
    except Exception as e:
        print(f"✗ Agent initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_preprocessing():
    """Test image preprocessing."""
    print("\n" + "="*80)
    print("TEST 4: Image Preprocessing")
    print("="*80)
    
    try:
        from diagnosis_agent.data import preprocess_for_model
        
        # Create dummy image
        dummy_img = create_dummy_image()
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            temp_path = f.name
            dummy_img.save(temp_path)
        
        # Preprocess
        tensor = preprocess_for_model(temp_path)
        
        # Clean up
        os.unlink(temp_path)
        
        assert tensor.shape == (1, 3, 224, 224), f"Expected shape (1, 3, 224, 224), got {tensor.shape}"
        print(f"✓ Preprocessing successful")
        print(f"✓ Output shape: {tensor.shape}")
        return True
    except Exception as e:
        print(f"✗ Preprocessing test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_classification():
    """Test classification functionality."""
    print("\n" + "="*80)
    print("TEST 5: Classification")
    print("="*80)
    
    try:
        agent = DiagnosisAgent(model_name='resnet50')
        
        # Create dummy image
        dummy_img = create_dummy_image()
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            temp_path = f.name
            dummy_img.save(temp_path)
        
        # Classify
        result = agent.classify_cells(temp_path)
        
        # Clean up
        os.unlink(temp_path)
        
        assert 'classification' in result, "Result should have 'classification' key"
        assert 'confidence' in result, "Result should have 'confidence' key"
        assert 'all_probabilities' in result, "Result should have 'all_probabilities' key"
        assert len(result['all_probabilities']) == 8, "Should have 8 class probabilities"
        
        print(f"✓ Classification successful")
        print(f"✓ Predicted class: {result['classification']}")
        print(f"✓ Confidence: {result['confidence']:.4f}")
        return True
    except Exception as e:
        print(f"✗ Classification test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_analysis():
    """Test complete image analysis."""
    print("\n" + "="*80)
    print("TEST 6: Complete Analysis")
    print("="*80)
    
    try:
        agent = DiagnosisAgent()
        
        # Create dummy image
        dummy_img = create_dummy_image()
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            temp_path = f.name
            dummy_img.save(temp_path)
        
        # Analyze
        result = agent.analyze_image(temp_path, perform_segmentation=True)
        
        # Clean up
        os.unlink(temp_path)
        
        assert result.classification in BETHESDA_CLASSES, "Classification should be a Bethesda class"
        assert 0 <= result.confidence <= 1, "Confidence should be between 0 and 1"
        assert len(result.all_probabilities) == 8, "Should have 8 probabilities"
        assert result.segmentation_mask is not None, "Should have segmentation mask"
        
        print(f"✓ Analysis successful")
        print(f"✓ Classification: {result.classification}")
        print(f"✓ Confidence: {result.confidence:.4f}")
        print(f"✓ Biopsy recommended: {result.biopsy_recommended}")
        print(f"✓ High risk: {result.high_risk}")
        return True
    except Exception as e:
        print(f"✗ Analysis test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("\n")
    print("╔" + "═"*78 + "╗")
    print("║" + " "*20 + "DIAGNOSIS AGENT TEST SUITE" + " "*32 + "║")
    print("╚" + "═"*78 + "╝")
    
    tests = [
        ("Module Imports", test_imports),
        ("Configuration", test_config),
        ("Agent Initialization", test_agent_initialization),
        ("Image Preprocessing", test_preprocessing),
        ("Classification", test_classification),
        ("Complete Analysis", test_analysis),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n✗ Test '{test_name}' crashed: {e}")
            import traceback
            traceback.print_exc()
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    print(f"\nTotal: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    
    if passed == total:
        print("\n🎉 All tests passed!")
        return 0
    else:
        print(f"\n⚠ {total - passed} test(s) failed")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
