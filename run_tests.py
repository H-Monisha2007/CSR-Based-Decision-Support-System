"""
Simple Test Runner for Pipeline Verification
"""

import sys
import os
import warnings

warnings.filterwarnings("ignore")

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import scipy.stats
import utils.config

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from tests.test_pipeline import (
    test_1_dataset_generation,
    test_2_preprocessing_pipeline,
    test_3_deep_learning_model,
    test_4_nlp_proposal_extractor,
    test_5_portfolio_optimizer,
    test_6_explainability_module,
)

if __name__ == "__main__":
    print("=" * 60)
    print("RUNNING PIPELINE TEST SUITE")
    print("=" * 60)
    
    tests = [
        ("1. Dataset Generation", test_1_dataset_generation),
        ("2. Preprocessing Pipeline", test_2_preprocessing_pipeline),
        ("3. Keras MLP Model", test_3_deep_learning_model),
        ("4. NLP Proposal Extractor", test_4_nlp_proposal_extractor),
        ("5. OR-Tools Optimizer", test_5_portfolio_optimizer),
        ("6. Explainability Module", test_6_explainability_module),
    ]
    
    passed = 0
    failed = 0
    
    for name, test_func in tests:
        try:
            test_func()
            print(f"  ✅ {name}: PASSED")
            passed += 1
        except Exception as e:
            print(f"  ❌ {name}: FAILED — {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print("=" * 60)
    print(f"SUMMARY: {passed} passed, {failed} failed")
    print("=" * 60)
    
    if failed > 0:
        sys.exit(1)
