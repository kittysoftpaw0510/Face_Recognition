#!/usr/bin/env python3
"""
Comprehensive Face Recognition Model Evaluation

This script provides a complete evaluation pipeline:
1. Model evaluation with detailed metrics
2. Analysis and reporting
3. CoreML conversion
4. Deployment recommendations

Usage:
    python comprehensive_evaluation.py --seeds data/seeds --gallery data/gallery
"""

import argparse
import sys
import os
import subprocess
from pathlib import Path

# Add current directory to path
sys.path.append('.')
from main import FaceRecognitionEvaluator


def run_comprehensive_evaluation(seeds_dir: str, gallery_dir: str):
    """Run comprehensive evaluation pipeline."""
    
    print("🚀 Comprehensive Face Recognition Evaluation")
    print("=" * 50)
    print("📱 Focus: Dynamic performance evaluation for iOS deployment")
    print("🎯 Metrics: Real performance measurements + Child-Adult confusion analysis")
    print("📊 Output: Comparative analysis and deployment recommendations")
    print("🔄 Approach: Dynamic evaluation without static performance targets")
    print()
    
    # Step 1: Run main evaluation
    print("🔄 Step 1: Running model evaluation...")
    evaluator = FaceRecognitionEvaluator()
    evaluator.run_evaluation(seeds_dir, gallery_dir)
    print("✅ Model evaluation complete!")
    
    # Step 2: Run analysis
    print("\n🔄 Step 2: Analyzing results...")
    result = subprocess.run([
        "python", "scripts/analyze_results.py"
    ], capture_output=True, text=True)
    
    if result.returncode == 0:
        print("✅ Analysis complete!")
    else:
        print(f"⚠️ Analysis had issues: {result.stderr}")
    
    # Step 3: Convert models to CoreML
    print("\n🔄 Step 3: Converting models to CoreML...")
    result = subprocess.run([
        "python", "scripts/convert_to_coreml.py", "--all"
    ], capture_output=True, text=True)
    
    if result.returncode == 0:
        print("✅ CoreML conversion complete!")
    else:
        print(f"⚠️ CoreML conversion had issues: {result.stderr}")
    
    # Summary
    print("\n🎉 Comprehensive evaluation pipeline complete!")
    print("📁 Results available in:")
    print("   📊 outputs/evaluations/     - Model evaluation results")
    print("   📱 outputs/models/          - CoreML and ONNX models")
    print("   📋 outputs/reports/         - Analysis reports")
    print("   🔧 outputs/conversions/     - Conversion summaries")
    print()
    print("🚀 Next steps:")
    print("   1. Check outputs/reports/comprehensive_analysis.md")
    print("   2. Review model recommendations")
    print("   3. Test CoreML models on iOS devices")


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Comprehensive Face Recognition Evaluation")
    parser.add_argument("--seeds", required=True, help="Path to seeds directory")
    parser.add_argument("--gallery", required=True, help="Path to gallery directory")
    
    args = parser.parse_args()
    
    # Validate paths
    if not Path(args.seeds).exists():
        print(f"❌ Seeds directory not found: {args.seeds}")
        return 1
    
    if not Path(args.gallery).exists():
        print(f"❌ Gallery directory not found: {args.gallery}")
        return 1
    
    # Run comprehensive evaluation
    try:
        run_comprehensive_evaluation(args.seeds, args.gallery)
        print("\n🎉 Comprehensive evaluation completed successfully!")
        return 0
        
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    main()
