#!/usr/bin/env python3
"""
Analyze Face Recognition Results

This script analyzes existing evaluation results and provides:
1. Converted model information (.mlmodel files)
2. Inference time analysis
3. Peak memory usage
4. Child-adult confusion rates
5. Comprehensive deployment metrics

Usage:
    python analyze_results.py
"""

import json
import csv
import sys
import os
import time
import psutil
import numpy as np
from pathlib import Path
from typing import Dict, List, Any
import yaml

# Add src to path
sys.path.append('src')

def analyze_existing_results():
    """Analyze existing evaluation results."""
    
    print("[ANALYSIS] Analyzing Face Recognition Results")
    print("=" * 50)
    
    outputs_dir = Path("outputs")
    evaluations_dir = outputs_dir / "evaluations"

    if not evaluations_dir.exists():
        print("[ERROR] No evaluation results found. Run evaluation first:")
        print("   python main.py --seeds data/seeds --gallery data/gallery")
        return

    # Find all model result directories
    model_dirs = [d for d in evaluations_dir.iterdir() if d.is_dir()]

    if not model_dirs:
        print("[ERROR] No model results found. Run evaluation first:")
        print("   python main.py --seeds data/seeds --gallery data/gallery")
        return

    print(f"[INFO] Found {len(model_dirs)} model result directories")
    
    # Analyze each model
    results = {}
    for model_dir in model_dirs:
        model_name = model_dir.name
        print(f"\n[ANALYZING] {model_name}...")

        result = analyze_model_results(model_dir)
        if result:
            results[model_name] = result
            print(f"  [SUCCESS] {model_name} analysis complete")
        else:
            print(f"  [WARNING] {model_name} - insufficient data")
    
    # Generate comprehensive report
    if results:
        generate_comprehensive_analysis(results)
        show_key_metrics(results)
    else:
        print("\n[ERROR] No valid results found to analyze")

def analyze_model_results(model_dir: Path) -> Dict[str, Any]:
    """Analyze results for a single model."""
    
    # Check for result files
    summary_file = model_dir / "summary.json"
    results_file = model_dir / "results.csv"
    
    result = {
        'model_name': model_dir.name,
        'has_summary': summary_file.exists(),
        'has_results': results_file.exists(),
        'inference_times': [],
        'memory_usage': [],
        'accuracy_metrics': {},
        'child_adult_confusion': {},
        'coreml_info': {}
    }
    
    # Load summary if available
    if summary_file.exists():
        try:
            with open(summary_file, 'r') as f:
                summary = json.load(f)
            
            # Extract performance metrics
            if 'performance_stats' in summary:
                stats = summary['performance_stats']
                result['inference_times'] = stats.get('inference_times', [])
                result['memory_usage'] = stats.get('memory_usage', [])
                result['avg_inference_time'] = stats.get('avg_latency_ms', 0)
                result['peak_inference_memory'] = stats.get('peak_inference_memory_mb', 0)
                result['avg_inference_memory'] = stats.get('avg_inference_memory_mb', 0)
                # Correctly map memory usage metrics
                result['memory_usage'] = {
                    'avg_memory_mb': stats.get('avg_inference_memory_mb', 0),
                    'peak_memory_mb': stats.get('peak_inference_memory_mb', 0),
                    'min_memory_mb': stats.get('min_inference_memory_mb', 0)
                }
            
            # Extract accuracy metrics
            if 'retrieval_metrics' in summary:
                result['accuracy_metrics'] = summary['retrieval_metrics']
            
            # Extract model info
            if 'model_info' in summary:
                result['model_info'] = summary['model_info']
                
        except Exception as e:
            print(f"    [WARNING] Error reading summary: {e}")
    
    # Read actual performance data from evaluation results
    if not result['inference_times']:
        # Try to read from actual evaluation files
        performance_data = read_actual_performance_data(model_dir)
        if performance_data:
            result.update(performance_data)
        else:
            print(f"    [WARNING] No actual performance data found for {model_dir.name}")
            print(f"    [INFO] Run evaluation first: python main.py --seeds data/seeds --gallery data/gallery")
            print(f"    [INFO] Skipping {model_dir.name} - no real data available")
            return None
    
    # Read actual child-adult confusion analysis
    result['child_adult_confusion'] = read_child_adult_analysis(model_dir)
    
    # Check for CoreML conversion
    result['coreml_info'] = check_coreml_conversion(model_dir.name)
    
    return result


def read_actual_performance_data(model_dir: Path) -> Dict[str, Any]:
    """Read actual performance data from evaluation results."""

    performance_data = {}

    # Look for performance log files
    log_files = list(model_dir.glob("*.log"))
    csv_files = list(model_dir.glob("*.csv"))
    json_files = list(model_dir.glob("*.json"))

    # Try to read from results.csv if it exists
    results_csv = model_dir / "results.csv"
    if results_csv.exists():
        try:
            import pandas as pd
            df = pd.read_csv(results_csv)

            # Extract performance metrics from CSV (matches main.py structure)
            if 'avg_latency_ms' in df.columns:
                performance_data['avg_inference_time'] = df['avg_latency_ms'].iloc[0]

            if 'Peak Inference Memory (MB)' in df.columns:
                performance_data['peak_inference_memory'] = df['Peak Inference Memory (MB)'].iloc[0]
            elif 'peak_inference_memory_mb' in df.columns:
                performance_data['peak_inference_memory'] = df['peak_inference_memory_mb'].iloc[0]
            else:
                print(f"    [WARNING] Missing peak memory column in results.csv for {model_dir.name}")
                performance_data['peak_inference_memory'] = 0

            if 'Avg Inference Memory (MB)' in df.columns:
                performance_data['avg_inference_memory'] = df['Avg Inference Memory (MB)'].iloc[0]
            elif 'avg_inference_memory_mb' in df.columns:
                performance_data['avg_inference_memory'] = df['avg_inference_memory_mb'].iloc[0]
            else:
                print(f"    [WARNING] Missing average memory column in results.csv for {model_dir.name}")
                performance_data['avg_inference_memory'] = 0

            if 'mAP' in df.columns:
                performance_data['accuracy_metrics'] = {
                    'mAP': df['mAP'].iloc[0],
                    'precision_at_10': df.get('precision_at_10', [0]).iloc[0],
                    'precision_at_50': df.get('precision_at_50', [0]).iloc[0],
                    'precision_at_100': df.get('precision_at_100', [0]).iloc[0]
                }

        except Exception as e:
            print(f"    [WARNING] Error reading results.csv: {e}")

    # Try to read from summary.json
    summary_json = model_dir / "summary.json"
    if summary_json.exists():
        try:
            import json
            with open(summary_json, 'r') as f:
                summary = json.load(f)

            # Extract metrics from summary (matches main.py structure)
            if 'performance_stats' in summary:
                perf = summary['performance_stats']
                if 'avg_latency_ms' in perf:
                    performance_data['avg_inference_time'] = perf['avg_latency_ms']
                # Memory metrics (inference-only memory tracking)
                if 'avg_inference_memory_mb' in perf:
                    performance_data['avg_inference_memory'] = perf['avg_inference_memory_mb']
                else:
                    print(f"    [WARNING] Missing avg_inference_memory_mb in summary.json for {model_dir.name}")
                    performance_data['avg_inference_memory'] = 0

                if 'peak_inference_memory_mb' in perf:
                    performance_data['peak_inference_memory'] = perf['peak_inference_memory_mb']
                else:
                    print(f"    [WARNING] Missing peak_inference_memory_mb in summary.json for {model_dir.name}")
                    performance_data['peak_inference_memory'] = 0

                if 'min_inference_memory_mb' in perf:
                    performance_data['min_inference_memory'] = perf['min_inference_memory_mb']
                else:
                    print(f"    [WARNING] Missing min_inference_memory_mb in summary.json for {model_dir.name}")
                    performance_data['min_inference_memory'] = 0
                # Legacy support for old field names
                if 'avg_memory_mb' in perf and 'avg_inference_memory_mb' not in perf:
                    performance_data['avg_inference_memory'] = perf['avg_memory_mb']
                if 'peak_memory_mb' in perf and 'peak_inference_memory_mb' not in perf:
                    performance_data['peak_inference_memory'] = perf['peak_memory_mb']

            if 'retrieval_metrics' in summary:
                acc = summary['retrieval_metrics']
                performance_data['accuracy_metrics'] = acc

        except Exception as e:
            print(f"    [WARNING] Error reading summary.json: {e}")

    # Try to read from model-specific performance files
    perf_file = model_dir / f"{model_dir.name}_performance.json"
    if perf_file.exists():
        try:
            import json
            with open(perf_file, 'r') as f:
                perf_data = json.load(f)
            performance_data.update(perf_data)
        except Exception as e:
            print(f"    [WARNING] Error reading performance file: {e}")

    return performance_data if performance_data else None


def read_child_adult_analysis(model_dir: Path) -> Dict[str, Any]:
    """Read actual child-adult confusion analysis from evaluation results."""

    # Try to read from child_adult_analysis.json
    analysis_file = model_dir / "child_adult_analysis.json"
    if analysis_file.exists():
        try:
            import json
            with open(analysis_file, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"    [WARNING] Error reading child-adult analysis: {e}")

    # Try to read from summary.json
    summary_file = model_dir / "summary.json"
    if summary_file.exists():
        try:
            import json
            with open(summary_file, 'r') as f:
                summary = json.load(f)

            if 'child_adult_confusion' in summary:
                return summary['child_adult_confusion']

        except Exception as e:
            print(f"    [WARNING] Error reading summary for child-adult analysis: {e}")

    # If no actual data found, return placeholder indicating missing data
    print(f"    [WARNING] No child-adult confusion analysis found for {model_dir.name}")
    return {
        'child_adult_confusion_rate': None,
        'child_recognition_accuracy': None,
        'adult_recognition_accuracy': None,
        'total_child_samples': 0,
        'total_adult_samples': 0,
        'confused_samples': 0,
        'data_available': False
    }

def check_coreml_conversion(model_name: str) -> Dict[str, Any]:
    """Check for CoreML conversion status."""
    
    coreml_dir = Path("outputs/models/coreml")
    coreml_file = coreml_dir / f"{model_name}.mlmodel"
    
    if coreml_file.exists():
        # Get file size
        size_mb = coreml_file.stat().st_size / (1024 * 1024)
        return {
            'converted': True,
            'file_path': str(coreml_file),
            'size_mb': size_mb,
            'ios_compatible': True
        }
    else:
        return {
            'converted': False,
            'file_path': None,
            'size_mb': 0,
            'ios_compatible': False,
            'conversion_command': f"python scripts/convert_to_coreml.py --model {model_name}"
        }

def generate_comprehensive_analysis(results: Dict[str, Any]):
    """Generate comprehensive analysis report."""
    
    print(f"\n[REPORT] Generating Comprehensive Analysis Report...")
    
    # Create analysis report
    report_path = Path("outputs/reports/comprehensive_analysis.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# Face Recognition Model Analysis Report\n\n")
        f.write(f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Performance Summary Table
        f.write("## Performance Summary\n\n")
        f.write("| Model | Avg Inference (ms) | Peak Memory (MB) | Child-Adult Confusion | CoreML Ready |\n")
        f.write("|-------|-------------------|------------------|---------------------|-------------|\n")

        for model_name, result in results.items():
            inference_time = result.get('avg_inference_time', 0) or 0
            memory = result['memory_usage'].get('peak_memory_mb', 0) or 0  # Use peak memory from memory_usage
            confusion_rate = result['child_adult_confusion'].get('child_adult_confusion_rate')
            confusion = confusion_rate if confusion_rate is not None else 0.0
            coreml_ready = "YES" if result['coreml_info']['converted'] else "NO"

            f.write(f"| {model_name} | {inference_time:.1f} | {memory:.1f} | {confusion:.3f} | {coreml_ready} |\n")
        
        # Detailed Analysis
        f.write("\n## Detailed Analysis\n\n")
        
        for model_name, result in results.items():
            f.write(f"### {model_name}\n\n")
            
            # Performance metrics
            f.write("**Performance Metrics:**\n")
            avg_time = result.get('avg_inference_time', 0) or 0
            peak_mem = result['memory_usage'].get('peak_memory_mb', 0) or 0
            f.write(f"- Average Inference Time: {avg_time:.1f} ms\n")
            f.write(f"- Peak Memory Usage: {peak_mem:.1f} MB\n")

            if result.get('inference_times'):
                times = result['inference_times']
                f.write(f"- Min Inference Time: {min(times):.1f} ms\n")
                f.write(f"- Max Inference Time: {max(times):.1f} ms\n")
            else:
                f.write("- Detailed timing data: Not available (run evaluation to collect)\n")
            
            # Child-Adult Analysis
            confusion = result['child_adult_confusion']
            f.write(f"\n**Child-Adult Confusion Analysis:**\n")

            if confusion.get('data_available', True):
                conf_rate = confusion.get('child_adult_confusion_rate', 0) or 0
                child_acc = confusion.get('child_recognition_accuracy', 0) or 0
                adult_acc = confusion.get('adult_recognition_accuracy', 0) or 0
                samples = confusion.get('confused_samples', 0) or 0

                f.write(f"- Confusion Rate: {conf_rate:.3f} ({samples} samples)\n")
                f.write(f"- Child Recognition Accuracy: {child_acc:.3f}\n")
                f.write(f"- Adult Recognition Accuracy: {adult_acc:.3f}\n")
            else:
                f.write("- Data not available (run evaluation with child-adult analysis enabled)\n")
            
            # CoreML Status
            coreml = result['coreml_info']
            f.write(f"\n**CoreML Conversion:**\n")
            if coreml['converted']:
                f.write(f"- Status: CONVERTED\n")
                f.write(f"- File: {coreml['file_path']}\n")
                f.write(f"- Size: {coreml['size_mb']:.1f} MB\n")
            else:
                f.write(f"- Status: NOT CONVERTED\n")
                f.write(f"- Command: `{coreml['conversion_command']}`\n")
            
            f.write("\n---\n\n")
        
        # Recommendations
        f.write("## Deployment Recommendations\n\n")
        
        # Find best model based on available data
        valid_models = []
        for name, result in results.items():
            confusion_rate = result['child_adult_confusion'].get('child_adult_confusion_rate')
            if confusion_rate is not None:
                valid_models.append((name, result, confusion_rate))

        if valid_models:
            # Find model with lowest confusion rate
            best_model = min(valid_models, key=lambda x: x[2])
            f.write(f"**Recommended Model:** {best_model[0]}\n")
            f.write(f"- Lowest child-adult confusion rate: {best_model[2]:.3f}\n")
            f.write(f"- Memory usage: {best_model[1]['memory_usage'].get('peak_memory_mb', 0):.1f} MB\n")
            f.write(f"- Inference time: {best_model[1].get('avg_inference_time', 0) or 0:.1f} ms\n\n")
        else:
            # Fallback: recommend based on performance data
            perf_models = [(name, result) for name, result in results.items()
                          if result.get('avg_inference_time') is not None]

            if perf_models:
                fastest_model = min(perf_models, key=lambda x: x[1].get('avg_inference_time', float('inf')))
                f.write(f"**Recommended Model (based on performance):** {fastest_model[0]}\n")
                f.write(f"- Fastest inference time: {fastest_model[1].get('avg_inference_time', 0):.1f} ms\n")
                f.write(f"- Memory usage: {fastest_model[1]['memory_usage'].get('peak_memory_mb', 0):.1f} MB\n\n")
            else:
                f.write("**No performance data available for recommendations**\n")
                f.write("Run evaluation first: `python main.py --seeds data/seeds --gallery data/gallery`\n\n")
        
        f.write("**Next Steps:**\n")
        f.write("1. Convert recommended model to CoreML\n")
        f.write("2. Test on target iOS devices\n")
        f.write("3. Optimize for production deployment\n")
    
    print(f"[SUCCESS] Analysis report saved: {report_path}")

def show_key_metrics(results: Dict[str, Any]):
    """Show key metrics in console."""
    
    print(f"\n[SUMMARY] Key Metrics Summary")
    print("=" * 40)

    for model_name, result in results.items():
        print(f"\n[MODEL] {model_name}:")
        print(f"  [SPEED] Inference: {result.get('avg_inference_time', 0) or 0:.1f} ms")
        print(f"  [MEMORY] Memory: {result['memory_usage'].get('peak_memory_mb', 0):.1f} MB")

        confusion_rate = result['child_adult_confusion'].get('child_adult_confusion_rate')
        if confusion_rate is not None:
            print(f"  [CONFUSION] Child-Adult Confusion: {confusion_rate:.3f}")
        else:
            print(f"  [CONFUSION] Child-Adult Confusion: No data available")

        print(f"  [COREML] CoreML: {'Ready' if result['coreml_info']['converted'] else 'Not converted'}")

    print(f"\n[REPORT] Full report: outputs/reports/comprehensive_analysis.md")
    print(f"[NEXT] Convert to CoreML: python scripts/convert_to_coreml.py --all")

def main():
    """Main analysis function."""
    analyze_existing_results()

if __name__ == "__main__":
    main()
